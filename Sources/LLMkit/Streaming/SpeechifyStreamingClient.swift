import Foundation

/// Speechify Homer dictation over a WebSocket.
///
/// Speechify ends a dictation after 5 minutes, so longer ones continue on a new connection and the texts are joined.
/// `commit()` ends the dictation and the whole transcript arrives on `finalizationEvents`. That stream finishes
/// without a value if any part fails.
public final class SpeechifyStreamingClient: StreamingTranscriptionProvider, Sendable {
    public let transcriptionEvents: AsyncStream<StreamingTranscriptionEvent>
    public let finalizationEvents: AsyncStream<String>
    private let session: SpeechifySession

    /// - Parameter polished: Returns text without fillers and false starts. Pass false for the words as spoken.
    public init(polished: Bool = true) {
        let events = AsyncStream.makeStream(of: StreamingTranscriptionEvent.self)
        let finals = AsyncStream.makeStream(of: String.self)
        transcriptionEvents = events.stream
        finalizationEvents = finals.stream
        session = SpeechifySession(polished: polished, events: events.continuation, finals: finals.continuation)
    }

    deinit {
        let session = session
        Task { await session.disconnect() }
    }

    /// Homer is English only and takes no language, so `language` is ignored.
    public func connect(apiKey: String, model: String, language: String?, customVocabulary: [String] = []) async throws {
        try await session.connect(apiKey: apiKey, model: model, vocabulary: customVocabulary)
    }

    public func sendAudioChunk(_ data: Data) async throws { try await session.send(data) }
    public func commit() async throws { try await session.commit() }
    public func disconnect() async { await session.disconnect() }
}

/// Runs one spoken dictation over as many Speechify dictations as its length needs.
actor SpeechifySession {
    private static let finishTimeout: TimeInterval = 10

    private let polished: Bool
    private let events: AsyncStream<StreamingTranscriptionEvent>.Continuation
    private let finals: AsyncStream<String>.Continuation
    private var request: URLRequest?
    private var context: String?

    private var connections: [SpeechifyConnection] = []
    private var finishing: [Task<String, Error>] = []
    /// Live text of each connection.
    private var texts: [String] = []
    private var sentBytes = 0
    private var openedAt = ContinuousClock.now
    private var held = Data()
    private var ended = false

    init(
        polished: Bool, events: AsyncStream<StreamingTranscriptionEvent>.Continuation,
        finals: AsyncStream<String>.Continuation
    ) {
        self.polished = polished
        self.events = events
        self.finals = finals
    }

    func connect(apiKey: String, model: String, vocabulary: [String]) async throws {
        try validateAPIKey(apiKey)
        guard !ended, connections.isEmpty else { throw LLMKitError.networkError("Session is already used.") }
        request = try SpeechifyDictation.request(apiKey: apiKey, model: model)
        context = try SpeechifyDictation.contextMessage(vocabulary: vocabulary)
        do {
            try await openConnection()
        } catch {
            fail(error)
            throw error
        }
        events.yield(.sessionStarted)
    }

    func send(_ audio: Data) async throws {
        guard !ended, let current = connections.last else {
            throw LLMKitError.networkError("Not connected to Speechify streaming.")
        }
        do {
            // Speechify counts the time a connection is open as well as its audio.
            let open = (ContinuousClock.now - openedAt) / .seconds(1)
            guard !held.isEmpty || SpeechifyDictation.isNearLimit(audioBytes: sentBytes, openSeconds: open) else {
                try await current.send(audio)
                sentBytes += audio.count
                return
            }
            // Near the limit, hold some audio back to find a quiet moment to switch at.
            held.append(audio)
            if held.count >= SpeechifyDictation.holdBytes { try await moveOn(from: current) }
        } catch {
            fail(error)
            throw error
        }
    }

    func commit() async throws {
        guard !ended, let current = connections.last else {
            throw LLMKitError.networkError("Not connected to Speechify streaming.")
        }
        do {
            try await current.send(held)
            finishing.append(finish(current))
            var results: [String] = []
            for task in finishing { results.append(try await task.value) }
            guard !ended else { return }
            let final = SpeechifyDictation.joined(results)
            events.yield(.committed(text: final))
            finals.yield(final)
            end()
        } catch {
            fail(error)
            throw error
        }
    }

    func disconnect() { end() }

    // MARK: - Private

    private func openConnection() async throws {
        guard let request else { return }
        let index = connections.count
        let connection = SpeechifyConnection { [weak self] update in await self?.received(update, from: index) }
        try await connection.connect(request, context: context)
        guard !ended else {
            await connection.close()
            throw CancellationError()
        }
        connections.append(connection)
        texts.append("")
        sentBytes = 0
        openedAt = .now
    }

    private func moveOn(from current: SpeechifyConnection) async throws {
        let cut = SpeechifyDictation.quietestOffset(in: held, from: 0, to: held.count)
        try await current.send(held.subdata(in: 0..<cut))
        finishing.append(finish(current))
        try await openConnection()
        let rest = held.subdata(in: cut..<held.count)
        held = Data()
        try await connections.last?.send(rest)
        sentBytes = rest.count
    }

    private func finish(_ connection: SpeechifyConnection) -> Task<String, Error> {
        let polished = polished
        return Task {
            try await withStreamingDeadline(seconds: Self.finishTimeout, timeoutError: LLMKitError.timeout) {
                try await connection.finish(polished: polished)
            }
        }
    }

    private func received(_ update: SpeechifyConnection.Update, from index: Int) {
        guard !ended, index < texts.count else { return }
        switch update {
        case .partial(let text):
            texts[index] = text
            events.yield(.partial(text: SpeechifyDictation.joined(texts)))
        case .failed(let error):
            fail(error)
        }
    }

    private func fail(_ error: Error) {
        guard !ended else { return }
        events.yield(.error(error.localizedDescription))
        end()
    }

    private func end() {
        ended = true
        for task in finishing { task.cancel() }
        for connection in connections { Task { await connection.close() } }
        events.finish()
        finals.finish()
    }
}

/// One Speechify dictation of up to 5 minutes.
actor SpeechifyConnection {
    enum Update: Sendable {
        case partial(String)
        case failed(Error)
    }

    private static let handshakeTimeout: TimeInterval = 10

    private let onUpdate: @Sendable (Update) async -> Void
    private let results: AsyncThrowingStream<(text: String, transcript: String), Error>
    private let resultContinuation: AsyncThrowingStream<(text: String, transcript: String), Error>.Continuation
    private var session: URLSession?
    private var socket: URLSessionWebSocketTask?
    private var receiver: Task<Void, Never>?
    private var ended = false
    private var failure: Error?

    init(onUpdate: @escaping @Sendable (Update) async -> Void = { _ in }) {
        self.onUpdate = onUpdate
        (results, resultContinuation) = AsyncThrowingStream.makeStream()
    }

    func connect(_ request: URLRequest, context: String?) async throws {
        let session = URLSession(configuration: .ephemeral)
        let socket = session.webSocketTask(with: request)
        self.session = session
        self.socket = socket
        socket.resume()

        do {
            try await withStreamingDeadline(seconds: Self.handshakeTimeout, timeoutError: LLMKitError.timeout) {
                while true {
                    switch SpeechifyDictation.event(from: try await socket.receive()) {
                    case .started:
                        if let context { try await socket.send(.string(context)) }
                        return
                    case .failed(let code, let message):
                        throw SpeechifyDictation.error(code: code, message: message)
                    default:
                        continue
                    }
                }
            }
            try Task.checkCancellation()
            guard !ended else { throw CancellationError() }
        } catch {
            let reported = Self.handshakeError(error, response: socket.response)
            end(throwing: reported)
            throw reported
        }

        receiver = Task { [weak self] in
            do {
                while !Task.isCancelled {
                    let message = try await socket.receive()
                    guard await self?.handle(message) == true else { return }
                }
            } catch {
                await self?.fail(LLMKitError.networkError(error.localizedDescription))
            }
        }
    }

    func send(_ audio: Data) async throws {
        for frame in SpeechifyDictation.frames(of: audio) { try await send(.data(frame)) }
    }

    /// Ends the audio and returns the finished text.
    func finish(polished: Bool) async throws -> String {
        try await send(.string(SpeechifyDictation.closeMessage))
        for try await result in results {
            return (polished ? result.text : result.transcript).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        throw CancellationError()
    }

    func close() { end(throwing: CancellationError()) }

    // MARK: - Private

    private func send(_ message: URLSessionWebSocketTask.Message) async throws {
        guard !ended, let socket else {
            throw failure ?? LLMKitError.networkError("Not connected to Speechify streaming.")
        }
        try await socket.send(message)
    }

    /// Returns false once the dictation is over.
    private func handle(_ message: URLSessionWebSocketTask.Message) async -> Bool {
        guard !ended else { return false }
        switch SpeechifyDictation.event(from: message) {
        case .partial(let text):
            await onUpdate(.partial(text))
        case .done(let reason, let text, let transcript):
            // Any other reason means the server stopped listening before the speaker did.
            guard reason == "closed" else {
                await fail(LLMKitError.networkError("Speechify ended the dictation early (\(reason))."))
                return false
            }
            resultContinuation.yield((text, transcript))
            end(throwing: nil)
            return false
        case .failed(let code, let message):
            await fail(SpeechifyDictation.error(code: code, message: message))
            return false
        case .started, .other:
            break
        }
        return true
    }

    private func fail(_ error: Error) async {
        guard !ended else { return }
        end(throwing: error)
        await onUpdate(.failed(error))
    }

    private func end(throwing error: Error?) {
        guard !ended else { return }
        ended = true
        failure = error
        receiver?.cancel()
        receiver = nil
        socket?.cancel(with: .normalClosure, reason: nil)
        socket = nil
        session?.invalidateAndCancel()
        session = nil
        resultContinuation.finish(throwing: error)
    }

    private static func handshakeError(_ error: Error, response: URLResponse?) -> Error {
        if error is LLMKitError || error is CancellationError { return error }
        if let status = (response as? HTTPURLResponse)?.statusCode, status != 101 {
            return LLMKitError.httpError(statusCode: status, message: "Speechify refused the connection.")
        }
        return LLMKitError.networkError(error.localizedDescription)
    }
}
