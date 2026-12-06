import Foundation

/// OpenRouter's speech-to-text endpoint (`/api/v1/audio/transcriptions`).
public struct OpenRouterTranscriptionClient: Sendable {
    public static let defaultMaxKeyterms = 1_000
    public static let maxKeytermLength = 100

    /// Transcribes audio through OpenRouter's speech-to-text endpoint.
    ///
    /// - Parameters:
    ///   - audioData: Raw audio bytes.
    ///   - fileName: Name of the audio file (e.g. `"recording.wav"`).
    ///   - apiKey: OpenRouter API key.
    ///   - model: OpenRouter STT model slug (e.g. `"mistralai/voxtral-small-transcribe-3-0"`).
    ///   - language: Optional ISO-639-1 language code. Pass `nil` or `"auto"` for auto-detect.
    ///   - keyterms: Optional domain terms to send as repeated `keyterms[]` fields.
    ///     Only pass keyterms for models that advertise `keyterms` support; OpenRouter returns HTTP 400 otherwise.
    ///   - maxKeyterms: Optional per-model cap on normalized keyterms (defaults to `defaultMaxKeyterms`).
    ///   - prompt: Optional context prompt for providers that honor `prompt` (e.g. OpenAI, Groq, Together).
    ///   - timeout: Request timeout in seconds (default 60).
    public static func transcribe(
        audioData: Data,
        fileName: String = "audio.wav",
        apiKey: String,
        model: String,
        language: String? = nil,
        keyterms: [String] = [],
        maxKeyterms: Int? = nil,
        prompt: String? = nil,
        timeout: TimeInterval = 60
    ) async throws -> String {
        try validateAPIKey(apiKey)

        let form = buildMultipartForm(
            audioData: audioData,
            fileName: fileName,
            model: model,
            language: language,
            keyterms: keyterms,
            maxKeyterms: maxKeyterms,
            prompt: prompt
        )

        var request = URLRequest(url: URL(string: "https://openrouter.ai/api/v1/audio/transcriptions")!)
        request.httpMethod = "POST"
        request.setValue(form.contentType, forHTTPHeaderField: "Content-Type")
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")

        let (data, response) = try await performUpload(request, data: form.data, timeout: timeout)
        try validateHTTPResponse(response, data: data)

        let result = try decodeJSON(TranscriptionResponse.self, from: data)
        guard let text = result.text, !text.isEmpty else {
            throw LLMKitError.noResultReturned
        }
        return text
    }

    /// Normalizes custom vocabulary terms to OpenRouter's `keyterms` schema constraints:
    /// trimmed, non-empty, <= 100 UTF-16 code units, case-insensitively deduplicated, and capped at `maxItems`.
    public static func normalizedKeyterms(_ terms: [String], maxItems: Int? = nil) -> [String] {
        let limit = min(maxItems ?? defaultMaxKeyterms, defaultMaxKeyterms)
        guard limit > 0 else { return [] }

        var seen = Set<String>()
        var result: [String] = []
        result.reserveCapacity(min(terms.count, limit))

        for term in terms {
            let trimmed = term.trimmingCharacters(in: .whitespacesAndNewlines)
            // OpenRouter validates item maxLength (100) using JavaScript string length (UTF-16 code units).
            guard !trimmed.isEmpty, trimmed.utf16.count <= maxKeytermLength else {
                continue
            }

            let key = trimmed.precomposedStringWithCanonicalMapping.lowercased()
            guard seen.insert(key).inserted else { continue }

            result.append(trimmed)
            if result.count == limit { break }
        }

        return result
    }

    static func buildMultipartForm(
        audioData: Data,
        fileName: String,
        model: String,
        language: String? = nil,
        keyterms: [String] = [],
        maxKeyterms: Int? = nil,
        prompt: String? = nil,
        boundary: String = "Boundary-\(UUID().uuidString)"
    ) -> MultipartFormData {
        var form = MultipartFormData(boundary: boundary)
        form.addFile(name: "file", fileName: fileName, mimeType: "audio/wav", fileData: audioData)
        form.addField(name: "model", value: model)

        if let language = language?.trimmingCharacters(in: .whitespacesAndNewlines),
           !language.isEmpty,
           language.lowercased() != "auto" {
            form.addField(name: "language", value: language)
        }

        for term in normalizedKeyterms(keyterms, maxItems: maxKeyterms) {
            form.addField(name: "keyterms[]", value: term)
        }

        if let prompt = prompt?.trimmingCharacters(in: .whitespacesAndNewlines),
           !prompt.isEmpty {
            form.addField(name: "prompt", value: prompt)
        }

        return form
    }

    private struct TranscriptionResponse: Decodable {
        let text: String?
    }
}
