import Foundation

/// Wire format shared by the Speechify streaming and batch clients.
/// API docs: https://docs.speechify.ai/build/guides/dictation/messages
enum SpeechifyDictation {
    /// The server ends the dictation with an error above this count.
    static let maximumTerms = 200
    static let closeMessage = #"{"type":"input.close"}"#

    private static let bytesPerSecond = 32_000  // 16 kHz mono PCM16.
    /// The server silently drops audio past 5 minutes, so recordings are split below that.
    static let maximumPieceBytes = 280 * bytesPerSecond
    private static let boundarySearchBytes = 30 * bytesPerSecond

    enum Event: Equatable {
        case started
        case partial(String)
        case done(reason: String, text: String, transcript: String)
        case failed(code: String, message: String)
        case other
    }

    static func request(apiKey: String, model: String) throws -> URLRequest {
        var components = URLComponents(string: "wss://api.speechify.ai/v1/audio/dictation/ws")!
        components.queryItems = [
            URLQueryItem(name: "input_format", value: "pcm_16000"),
            URLQueryItem(name: "model", value: model),
        ]
        guard let url = components.url else { throw LLMKitError.invalidURL(components.path) }
        var request = URLRequest(url: url)
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        return request
    }

    /// Returns nil when there are no usable terms.
    static func contextMessage(vocabulary: [String]) throws -> String? {
        var seen = Set<String>()
        let terms = vocabulary
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty && seen.insert($0.lowercased()).inserted }
            .prefix(maximumTerms)
        guard !terms.isEmpty else { return nil }
        let message: [String: Any] = ["type": "input.context", "context": ["dictionary": Array(terms)]]
        return String(decoding: try JSONSerialization.data(withJSONObject: message), as: UTF8.self)
    }

    static func event(from message: URLSessionWebSocketTask.Message) -> Event {
        let data: Data
        switch message {
        case .string(let text): data = Data(text.utf8)
        case .data(let bytes): data = bytes
        @unknown default: return .other
        }
        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return .other }

        switch json["type"] as? String {
        case "dictation.started":
            return .started
        case "dictation.partial":
            return .partial(json["text"] as? String ?? "")
        case "dictation.done":
            return .done(
                reason: json["reason"] as? String ?? "",
                text: json["text"] as? String ?? "",
                transcript: json["transcript"] as? String ?? "")
        case "dictation.error":
            let error = json["error"] as? [String: Any]
            let code = error?["code"] as? String ?? "unknown"
            return .failed(code: code, message: error?["message"] as? String ?? code)
        default:
            return .other
        }
    }

    /// Failures on Speechify's side map to 503, so they can be told apart from bad requests.
    static func error(code: String, message: String) -> LLMKitError {
        let isServerFault = ["upstream_failure", "internal_error", "service_unavailable"].contains(code)
        return .httpError(statusCode: isServerFault ? 503 : 400, message: message)
    }

    static func joined(_ texts: [String]) -> String {
        texts.filter { !$0.isEmpty }.joined(separator: " ")
    }

    // MARK: - Long dictations

    /// Audio held back to find a quiet moment for moving to a new connection.
    static let holdBytes = 10 * bytesPerSecond

    static func isNearLimit(audioBytes: Int, openSeconds: Double) -> Bool {
        max(Double(audioBytes) / Double(bytesPerSecond), openSeconds) >= 270
    }

    /// Splits audio into messages, which Speechify limits to 256 KiB.
    static func frames(of pcm: Data) -> [Data] {
        stride(from: 0, to: pcm.count, by: bytesPerSecond).map {
            pcm.subdata(in: $0..<min($0 + bytesPerSecond, pcm.count))
        }
    }

    // MARK: - Recordings

    /// Extracts the samples from a 16 kHz mono PCM16 WAV file.
    static func pcm(fromWAV wav: Data) throws -> Data {
        let bytes = [UInt8](wav)
        func integer(at offset: Int, count: Int) -> Int {
            (0..<count).reduce(0) { $0 | Int(bytes[offset + $1]) << (8 * $1) }
        }
        func tag(at offset: Int) -> String { String(decoding: bytes[offset..<offset + 4], as: UTF8.self) }

        guard bytes.count >= 12, tag(at: 0) == "RIFF", tag(at: 8) == "WAVE" else {
            throw LLMKitError.encodingError
        }
        var offset = 12
        var isSupported = false
        while offset + 8 <= bytes.count {
            let name = tag(at: offset)
            let size = integer(at: offset + 4, count: 4)
            let body = offset + 8
            if name == "fmt ", size >= 16, body + 16 <= bytes.count {
                isSupported = integer(at: body + 2, count: 2) == 1
                    && integer(at: body + 4, count: 4) == 16_000
                    && integer(at: body + 14, count: 2) == 16
            } else if name == "data" {
                guard isSupported else { break }
                // The size can be wrong if the recording was not closed cleanly.
                let end = size == 0 ? bytes.count : min(body + size, bytes.count)
                return Data(bytes[body..<end - (end - body) % 2])
            }
            offset = body + size + size % 2
        }
        throw LLMKitError.encodingError
    }

    /// Splits long audio at the quietest moment near each limit, so words stay whole.
    static func pieces(
        of pcm: Data, maximumBytes: Int = maximumPieceBytes, searchBytes: Int = boundarySearchBytes
    ) -> [Data] {
        var pieces: [Data] = []
        var start = pcm.startIndex
        while pcm.endIndex - start > maximumBytes {
            let limit = start + maximumBytes
            let cut = quietestOffset(in: pcm, from: limit - searchBytes, to: limit)
            pieces.append(Data(pcm[start..<cut]))
            start = cut
        }
        pieces.append(Data(pcm[start...]))
        return pieces
    }

    /// The middle of the quietest 200 ms window in the range.
    static func quietestOffset(in pcm: Data, from start: Int, to end: Int) -> Int {
        let window = bytesPerSecond / 5
        var best = (offset: end, energy: Double.infinity)
        pcm.withUnsafeBytes { raw in
            for offset in stride(from: start, through: end - window, by: window / 2) {
                let energy = stride(from: offset, to: offset + window, by: 2).reduce(0.0) { sum, byte in
                    let index = byte - pcm.startIndex
                    let sample = Double(Int16(littleEndian: raw.loadUnaligned(fromByteOffset: index, as: Int16.self)))
                    return sum + sample * sample
                }
                // On a tie, the later cut keeps pieces longer.
                if energy <= best.energy { best = (offset + window / 2, energy) }
            }
        }
        return best.offset
    }
}
