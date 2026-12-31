import Foundation

/// AssemblyAI realtime transport. Model identifiers are passed directly to the
/// API so new compatible models can be selected without updating this library.
///
/// Connects to `wss://streaming.assemblyai.com/v3/ws` and sends raw PCM16,
/// 16 kHz, mono, little-endian audio frames.
public final class AssemblyAIStreamingClient: StreamingTranscriptionProvider, @unchecked Sendable {
    private static let keytermLimit = 100
    private static let minimumChunkBytes = 1_600
    private static let defaultEndpoint = "wss://streaming.assemblyai.com/v3/ws"

    private let endpoint: String
    private var eventsContinuation: AsyncStream<StreamingTranscriptionEvent>.Continuation?
    private var finalizationContinuation: AsyncStream<String>.Continuation?
    public let finalizationEvents: AsyncStream<String>

    /// Guards the state below. `disconnect()` can run while audio is being sent and transcripts are arriving.
    private let stateLock = NSLock()
    private var webSocketTask: URLSessionWebSocketTask?
    private var urlSession: URLSession?
    private var receiveTask: Task<Void, Never>?
    private var pendingAudio = Data()
    private var committedTurns: [Int: String] = [:]
    private var didSendTerminate = false
    private var didReceiveTermination = false

    public private(set) var transcriptionEvents: AsyncStream<StreamingTranscriptionEvent>

    public convenience init() {
        self.init(endpoint: Self.defaultEndpoint)
    }

    /// Tests connect to a local server.
    init(endpoint: String) {
        self.endpoint = endpoint
        var continuation: AsyncStream<StreamingTranscriptionEvent>.Continuation!
        var finalContinuation: AsyncStream<String>.Continuation!
        finalizationEvents = AsyncStream { finalContinuation = $0 }
        finalizationContinuation = finalContinuation
        transcriptionEvents = AsyncStream { continuation = $0 }
        eventsContinuation = continuation
    }

    deinit {
        receiveTask?.cancel()
        webSocketTask?.cancel(with: .normalClosure, reason: nil)
        urlSession?.invalidateAndCancel()
        eventsContinuation?.finish()
        finalizationContinuation?.finish()
    }

    public func connect(apiKey: String, model: String, language: String?, customVocabulary: [String] = []) async throws {
        try await connect(apiKey: apiKey, model: model, language: language, prompt: nil, customVocabulary: customVocabulary)
    }

    /// Additional connection parameters are forwarded to AssemblyAI, allowing
    /// callers to adopt new API options without waiting for a library release.
    /// They override default parameters, but cannot override model selection or
    /// inject authentication into the URL. JSON-valued options must be encoded
    /// as JSON strings (for example, `language_codes: "[\"en\",\"es\"]"`).
    public func connect(
        apiKey: String,
        model: String,
        language: String?,
        prompt: String?,
        customVocabulary: [String] = [],
        additionalParameters: [String: String] = [:]
    ) async throws {
        guard !apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw LLMKitError.missingAPIKey
        }

        guard let url = Self.streamingURL(endpoint: endpoint, model: model, language: language, customVocabulary: customVocabulary, prompt: prompt, additionalParameters: additionalParameters) else {
            throw LLMKitError.invalidURL(endpoint)
        }

        var request = URLRequest(url: url)
        request.setValue(apiKey, forHTTPHeaderField: "Authorization")

        let session = URLSession(configuration: .default)
        let task = session.webSocketTask(with: request)
        stateLock.withLock {
            urlSession = session
            webSocketTask = task
            pendingAudio.removeAll(keepingCapacity: true)
            committedTurns.removeAll()
            didSendTerminate = false
            didReceiveTermination = false
        }
        task.resume()

        do {
            try await waitForBeginEvent(from: task)
        } catch {
            task.cancel(with: .normalClosure, reason: nil)
            session.invalidateAndCancel()
            stateLock.withLock {
                webSocketTask = nil
                urlSession = nil
            }
            throw error
        }

        stateLock.withLock {
            receiveTask = Task { [weak self] in
                await self?.receiveLoop()
            }
        }
    }

    public func sendAudioChunk(_ data: Data) async throws {
        let connectedTask = stateLock.withLock { () -> URLSessionWebSocketTask? in
            guard let webSocketTask else { return nil }
            pendingAudio.append(data)
            return webSocketTask
        }
        guard let task = connectedTask else {
            throw LLMKitError.networkError("Not connected to AssemblyAI streaming.")
        }

        while let chunk = takeChunk(for: task) {
            try await task.send(.data(chunk))
        }
    }

    public func commit() async throws {
        let connected = stateLock.withLock { () -> (task: URLSessionWebSocketTask, tail: Data)? in
            guard let webSocketTask else { return nil }
            defer { pendingAudio.removeAll(keepingCapacity: true) }
            return (webSocketTask, pendingAudio)
        }
        guard let (task, tail) = connected else {
            throw LLMKitError.networkError("Not connected to AssemblyAI streaming.")
        }

        if !tail.isEmpty {
            // The API requires at least 50 ms per frame, including the final tail.
            let padding = Data(count: max(0, Self.minimumChunkBytes - tail.count))
            try await task.send(.data(tail + padding))
        }

        stateLock.withLock { didSendTerminate = true }
        try await task.send(.string(#"{"type":"Terminate"}"#))
    }

    public func disconnect() async {
        let released = releaseConnection()
        released.receiveTask?.cancel()

        if let task = released.socket {
            if !released.didSendTerminate {
                try? await task.send(.string(#"{"type":"Terminate"}"#))
            }
            task.cancel(with: .normalClosure, reason: nil)
        }

        released.session?.invalidateAndCancel()
        eventsContinuation?.finish()
        finalizationContinuation?.finish()
    }

    // MARK: - Private

    /// Removes the chunk before it is sent, because `disconnect()` can clear the audio during the send.
    private func takeChunk(for task: URLSessionWebSocketTask) -> Data? {
        stateLock.withLock {
            guard webSocketTask === task, pendingAudio.count >= Self.minimumChunkBytes else { return nil }
            defer { pendingAudio.removeFirst(Self.minimumChunkBytes) }
            return Data(pendingAudio.prefix(Self.minimumChunkBytes))
        }
    }

    /// Resets the state at once, so that no more audio is sent, and returns what still has to be closed.
    private func releaseConnection() -> (
        socket: URLSessionWebSocketTask?, session: URLSession?, receiveTask: Task<Void, Never>?, didSendTerminate: Bool
    ) {
        stateLock.withLock {
            defer {
                webSocketTask = nil
                urlSession = nil
                receiveTask = nil
                pendingAudio.removeAll(keepingCapacity: false)
                committedTurns.removeAll()
                didSendTerminate = false
                didReceiveTermination = false
            }
            return (webSocketTask, urlSession, receiveTask, didSendTerminate)
        }
    }

    static func streamingURL(endpoint: String = defaultEndpoint, model: String, language: String?, customVocabulary: [String], prompt: String? = nil, additionalParameters: [String: String] = [:]) -> URL? {
        guard !model.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return nil
        }

        var components = URLComponents(string: endpoint)
        var queryItems = [
            URLQueryItem(name: "sample_rate", value: "16000"),
            URLQueryItem(name: "encoding", value: "pcm_s16le"),
            URLQueryItem(name: "speech_model", value: model),
            URLQueryItem(name: "mode", value: "balanced")
        ]

        if let language,
           !language.isEmpty,
           language != "auto" {
            queryItems.append(URLQueryItem(name: "language_codes", value: jsonArrayString([language])))
        }

        let keyterms = normalizedKeyterms(customVocabulary)
        if let keytermsJSON = jsonArrayString(keyterms), !keyterms.isEmpty {
            queryItems.append(URLQueryItem(name: "keyterms_prompt", value: keytermsJSON))
        }

        if let prompt, !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            queryItems.append(URLQueryItem(name: "prompt", value: prompt))
        }
        let protectedParameters: Set<String> = ["speech_model", "token", "api_key", "authorization"]
        for (name, value) in additionalParameters.sorted(by: { $0.key < $1.key }) {
            guard !protectedParameters.contains(name.lowercased()) else { continue }
            queryItems.removeAll { $0.name == name }
            queryItems.append(URLQueryItem(name: name, value: value))
        }

        components?.queryItems = queryItems
        return components?.url
    }

    private static func normalizedKeyterms(_ customVocabulary: [String]) -> [String] {
        var seen = Set<String>()
        var result: [String] = []
        for term in customVocabulary {
            let trimmed = term.trimmingCharacters(in: .whitespacesAndNewlines)
            let wordCount = trimmed.split(separator: " ").count
            guard !trimmed.isEmpty, trimmed.count <= 50, wordCount <= 6 else { continue }
            let key = trimmed.lowercased()
            guard !seen.contains(key) else { continue }
            seen.insert(key)
            result.append(trimmed)
            if result.count == keytermLimit { break }
        }
        return result
    }

    private static func jsonArrayString(_ values: [String]) -> String? {
        guard JSONSerialization.isValidJSONObject(values),
              let data = try? JSONSerialization.data(withJSONObject: values),
              let string = String(data: data, encoding: .utf8) else {
            return nil
        }
        return string
    }

    private func waitForBeginEvent(from task: URLSessionWebSocketTask) async throws {
        do {
            while true {
                let message = try await task.receive()
                let text: String?
                switch message {
                case .string(let value):
                    text = value
                case .data(let data):
                    text = String(data: data, encoding: .utf8)
                @unknown default:
                    text = nil
                }

                guard let text else { continue }
                guard let data = text.data(using: .utf8),
                      let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                    continue
                }

                if let error = Self.serverError(json) {
                    throw LLMKitError.httpError(statusCode: 400, message: error)
                }

                if json["type"] as? String == "Begin" {
                    eventsContinuation?.yield(.sessionStarted)
                    return
                }

                handleMessage(json, from: task)
            }
        } catch let error as LLMKitError {
            throw error
        } catch {
            throw LLMKitError.networkError("Failed to start AssemblyAI streaming session: \(error.localizedDescription)")
        }
    }

    private func receiveLoop() async {
        guard let task = stateLock.withLock({ webSocketTask }) else { return }

        while !Task.isCancelled && !stateLock.withLock({ didReceiveTermination }) {
            do {
                let message = try await task.receive()
                // Messages from a connection that disconnect() has released are dropped.
                guard stateLock.withLock({ webSocketTask === task }) else { return }
                switch message {
                case .string(let text):
                    handleTextMessage(text, from: task)
                case .data(let data):
                    if let text = String(data: data, encoding: .utf8) {
                        handleTextMessage(text, from: task)
                    }
                @unknown default:
                    break
                }
            } catch {
                if !Task.isCancelled {
                    eventsContinuation?.yield(.error(error.localizedDescription))
                }
                break
            }
        }
    }

    private func handleTextMessage(_ text: String, from task: URLSessionWebSocketTask) {
        guard let data = text.data(using: .utf8),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return }
        handleMessage(json, from: task)
    }

    private static func serverError(_ json: [String: Any]) -> String? {
        if let error = json["error"] as? String { return error }
        if json["type"] as? String == "Error" {
            return json["message"] as? String ?? "AssemblyAI streaming failed."
        }
        return nil
    }

    /// `disconnect()` clears the turns at once, so what still arrives on that connection must not become the transcript.
    private func handleMessage(_ json: [String: Any], from task: URLSessionWebSocketTask) {
        if let error = Self.serverError(json) {
            eventsContinuation?.yield(.error(error))
            return
        }

        guard let type = json["type"] as? String else { return }
        switch type {
        case "Turn":
            handleTurn(json, from: task)
        case "Termination":
            let transcript = stateLock.withLock { () -> String? in
                guard webSocketTask === task else { return nil }
                didReceiveTermination = true
                return committedTurns.keys.sorted().compactMap { committedTurns[$0] }.joined(separator: " ")
            }
            guard let text = transcript else { return }
            finalizationContinuation?.yield(text)
            finalizationContinuation?.finish()
            eventsContinuation?.yield(.committed(text: ""))
        default:
            break
        }
    }

    private func handleTurn(_ json: [String: Any], from task: URLSessionWebSocketTask) {
        let transcript = (json["transcript"] as? String) ?? ""
        guard !transcript.isEmpty else { return }

        let endOfTurn = (json["end_of_turn"] as? Bool) ?? false
        let turnOrder = json["turn_order"] as? Int

        if endOfTurn, let turnOrder {
            let isNewTurn = stateLock.withLock {
                webSocketTask === task && committedTurns.updateValue(transcript, forKey: turnOrder) == nil
            }
            if isNewTurn {
                eventsContinuation?.yield(.committed(text: transcript))
            }
        } else if !endOfTurn {
            eventsContinuation?.yield(.partial(text: transcript))
        }
    }
}
