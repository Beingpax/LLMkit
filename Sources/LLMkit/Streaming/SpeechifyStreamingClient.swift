import Foundation

/// Speechify Homer dictation over a WebSocket. One client is one dictation.
///
/// `commit()` ends the dictation and the whole transcript arrives on `finalizationEvents`. That stream finishes
/// without a value if the dictation fails or the server ends it early, such as at its 5-minute limit.
public final class SpeechifyStreamingClient: StreamingTranscriptionProvider, Sendable {
    public let transcriptionEvents: AsyncStream<StreamingTranscriptionEvent>
    public let finalizationEvents: AsyncStream<String>
    private let connection: SpeechifyConnection

    /// - Parameter polished: Returns text without fillers and false starts. Pass false for the words as spoken.
    public init(polished: Bool = true) {
        let events = AsyncStream.makeStream(of: StreamingTranscriptionEvent.self)
        let finals = AsyncStream.makeStream(of: String.self)
        transcriptionEvents = events.stream
        finalizationEvents = finals.stream
        connection = SpeechifyConnection(polished: polished, events: events.continuation, finals: finals.continuation)
    }

    deinit {
        let connection = connection
        Task { await connection.disconnect() }
    }

    /// Homer is English only and takes no language, so `language` is ignored.
    public func connect(apiKey: String, model: String, language: String?, customVocabulary: [String] = []) async throws {
        try await connection.connect(apiKey: apiKey, model: model, vocabulary: customVocabulary)
    }

    public func sendAudioChunk(_ data: Data) async throws { try await connection.send(.data(data)) }
    public func commit() async throws { try await connection.send(.string(SpeechifyDictation.closeMessage)) }
    public func disconnect() async { await connection.disconnect() }

    /// Why the dictation ended without a transcript.
    var failure: Error? { get async { await connection.failure } }
}

actor SpeechifyConnection {
    private static let handshakeTimeout: TimeInterval = 10

    private let polished: Bool
    private let events: AsyncStream<StreamingTranscriptionEvent>.Continuation
    private let finals: AsyncStream<String>.Continuation
    private var session: URLSession?
    private var socket: URLSessionWebSocketTask?
    private var receiver: Task<Void, Never>?
    private var ended = false
    private(set) var failure: Error?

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
        guard !ended, socket == nil else { throw LLMKitError.networkError("Session is already used.") }
        let request = try SpeechifyDictation.request(apiKey: apiKey, model: model)
        let context = try SpeechifyDictation.contextMessage(vocabulary: vocabulary)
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
                    case .failed(_, let message):
                        throw LLMKitError.networkError(message)
                    default:
                        continue
                    }
                }
            }
            try Task.checkCancellation()
            guard !ended else { throw CancellationError() }
        } catch {
            let reported = Self.handshakeError(error, response: socket.response)
            fail(reported)
            throw reported
        }

        events.yield(.sessionStarted)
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

    func send(_ message: URLSessionWebSocketTask.Message) async throws {
        guard !ended, let socket else {
            throw failure ?? LLMKitError.networkError("Not connected to Speechify streaming.")
        }
        try await socket.send(message)
    }

    func disconnect() {
        end()
    }

    /// Returns false once the dictation is over.
    private func handle(_ message: URLSessionWebSocketTask.Message) -> Bool {
        guard !ended else { return false }
        switch SpeechifyDictation.event(from: message) {
        case .partial(let text):
            events.yield(.partial(text: text))
            return true
        case .done(let reason, let text, let transcript):
            // Any other reason means the server stopped listening before the speaker did.
            guard reason == "closed" else {
                fail(LLMKitError.networkError("Speechify ended the dictation early (\(reason))."))
                return false
            }
            let final = (polished ? text : transcript).trimmingCharacters(in: .whitespacesAndNewlines)
            events.yield(.committed(text: final))
            finals.yield(final)
            end()
            return false
        case .failed(_, let message):
            fail(LLMKitError.networkError(message))
            return false
        case .started, .other:
            return true
        }
    }

    private func fail(_ error: Error) {
        guard !ended else { return }
        failure = error
        events.yield(.error(error.localizedDescription))
        end()
    }

    private func end() {
        ended = true
        receiver?.cancel()
        receiver = nil
        socket?.cancel(with: .normalClosure, reason: nil)
        socket = nil
        session?.invalidateAndCancel()
        session = nil
        events.finish()
        finals.finish()
    }

    private static func handshakeError(_ error: Error, response: URLResponse?) -> Error {
        if error is LLMKitError || error is CancellationError { return error }
        if let status = (response as? HTTPURLResponse)?.statusCode, status != 101 {
            return LLMKitError.httpError(statusCode: status, message: "Speechify refused the connection.")
        }
        return LLMKitError.networkError(error.localizedDescription)
    }
}
