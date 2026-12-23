import Foundation

/// Transcribes recordings with Speechify Homer. Speechify has no upload endpoint, so audio goes over its dictation socket.
public struct SpeechifyClient: Sendable {
    /// The Free plan allows three dictations at a time, so this leaves one for live use.
    private static let maximumConcurrentPieces = 2

    /// - Parameters:
    ///   - audioData: A 16 kHz mono PCM16 WAV file of any length.
    ///   - polished: Returns text without fillers and false starts. Pass false for the words as spoken.
    ///   - timeout: Limit for each send and for the final result, so a slow upload is not cut off.
    public static func transcribe(
        audioData: Data, apiKey: String, model: String, customVocabulary: [String] = [],
        polished: Bool = true, timeout: TimeInterval = 60
    ) async throws -> String {
        try validateAPIKey(apiKey)
        let request = try SpeechifyDictation.request(apiKey: apiKey, model: model)
        let context = try SpeechifyDictation.contextMessage(vocabulary: customVocabulary)
        let pieces = SpeechifyDictation.pieces(of: try SpeechifyDictation.pcm(fromWAV: audioData))

        return try await withThrowingTaskGroup(of: (Int, String).self) { group in
            var texts = [String](repeating: "", count: pieces.count)
            for (index, piece) in pieces.enumerated() {
                if index >= maximumConcurrentPieces, let (done, text) = try await group.next() { texts[done] = text }
                group.addTask {
                    (index, try await dictateWithRetry(
                        piece, request: request, context: context, polished: polished, timeout: timeout))
                }
            }
            for try await (done, text) in group { texts[done] = text }
            return SpeechifyDictation.joined(texts)
        }
    }

    /// Opens a dictation and sends no audio, which Speechify does not bill.
    public static func verifyAPIKey(_ apiKey: String, model: String) async -> (isValid: Bool, errorMessage: String?) {
        let client = SpeechifyStreamingClient()
        do {
            try await client.connect(apiKey: apiKey, model: model, language: nil)
            await client.disconnect()
            return (true, nil)
        } catch LLMKitError.httpError(statusCode: 401, _) {
            return (false, "Invalid Speechify API key.")
        } catch LLMKitError.httpError(statusCode: 403, _) {
            return (false, "This Speechify key or plan does not include dictation.")
        } catch {
            return (false, error.localizedDescription)
        }
    }

    /// Tries a part again when Speechify is busy or fails, so one hiccup does not lose a long recording.
    private static func dictateWithRetry(
        _ pcm: Data, request: URLRequest, context: String?, polished: Bool, timeout: TimeInterval
    ) async throws -> String {
        for delay in [1.0, 3.0] {
            do {
                return try await dictate(pcm, request: request, context: context, polished: polished, timeout: timeout)
            } catch LLMKitError.httpError(let status, _) where status == 429 || status >= 500 {
                try await Task.sleep(for: .seconds(delay))
            }
        }
        return try await dictate(pcm, request: request, context: context, polished: polished, timeout: timeout)
    }

    private static func dictate(
        _ pcm: Data, request: URLRequest, context: String?, polished: Bool, timeout: TimeInterval
    ) async throws -> String {
        let connection = SpeechifyConnection()
        do {
            try await connection.connect(request, context: context)
            for frame in SpeechifyDictation.frames(of: pcm) {
                try await withStreamingDeadline(seconds: timeout, timeoutError: LLMKitError.timeout) {
                    try await connection.send(frame)
                }
            }
            return try await withStreamingDeadline(seconds: timeout, timeoutError: LLMKitError.timeout) {
                try await connection.finish(polished: polished)
            }
        } catch {
            await connection.close()
            throw error
        }
    }
}
