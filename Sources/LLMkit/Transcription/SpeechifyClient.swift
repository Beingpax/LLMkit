import Foundation

/// Transcribes recordings with Speechify Homer. Speechify has no upload endpoint, so audio goes over its dictation socket.
public struct SpeechifyClient: Sendable {
    private static let frameBytes = 32_000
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
        let pieces = SpeechifyDictation.pieces(of: try SpeechifyDictation.pcm(fromWAV: audioData))

        return try await withThrowingTaskGroup(of: (Int, String).self) { group in
            var texts = [String](repeating: "", count: pieces.count)
            for (index, piece) in pieces.enumerated() {
                if index >= maximumConcurrentPieces, let (done, text) = try await group.next() { texts[done] = text }
                group.addTask {
                    let text = try await dictate(
                        piece, apiKey: apiKey, model: model, customVocabulary: customVocabulary,
                        polished: polished, timeout: timeout)
                    return (index, text)
                }
            }
            for try await (done, text) in group { texts[done] = text }
            return texts.filter { !$0.isEmpty }.joined(separator: " ")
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

    private static func dictate(
        _ pcm: Data, apiKey: String, model: String, customVocabulary: [String], polished: Bool, timeout: TimeInterval
    ) async throws -> String {
        let client = SpeechifyStreamingClient(polished: polished)
        do {
            try await client.connect(apiKey: apiKey, model: model, language: nil, customVocabulary: customVocabulary)
            for start in stride(from: 0, to: pcm.count, by: frameBytes) {
                let frame = pcm.subdata(in: start..<min(start + frameBytes, pcm.count))
                try await withStreamingDeadline(seconds: timeout, timeoutError: LLMKitError.timeout) {
                    try await client.sendAudioChunk(frame)
                }
            }
            let text = try await withStreamingDeadline(seconds: timeout, timeoutError: LLMKitError.timeout) {
                try await client.commit()
                for await text in client.finalizationEvents { return text }
                throw await client.failure ?? LLMKitError.noResultReturned
            }
            await client.disconnect()
            return text
        } catch {
            await client.disconnect()
            throw error
        }
    }
}
