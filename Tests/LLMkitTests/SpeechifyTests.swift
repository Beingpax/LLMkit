import Foundation
import Testing

@testable import LLMkit

struct SpeechifyTests {
    @Test func contextCapsAndDeduplicatesVocabulary() throws {
        let terms = [" Kestrel ", "kestrel", ""] + (0..<300).map { "Term\($0)" }
        let message = try #require(try SpeechifyDictation.contextMessage(vocabulary: terms))
        let object = try #require(try JSONSerialization.jsonObject(with: Data(message.utf8)) as? [String: Any])
        let context = try #require(object["context"] as? [String: Any])
        let dictionary = try #require(context["dictionary"] as? [String])
        #expect(object["type"] as? String == "input.context")
        #expect(dictionary.count == 200)
        #expect(dictionary.prefix(2) == ["Kestrel", "Term0"])
        #expect(try SpeechifyDictation.contextMessage(vocabulary: [" "]) == nil)
    }

    @Test func parsesServerEvents() {
        func event(_ json: String) -> SpeechifyDictation.Event { SpeechifyDictation.event(from: .string(json)) }
        #expect(event(#"{"type":"dictation.started"}"#) == .started)
        #expect(event(#"{"type":"dictation.partial","text":"hi"}"#) == .partial("hi"))
        #expect(
            event(#"{"type":"dictation.done","reason":"session_limit","text":"Hi.","transcript":"Um, hi."}"#)
                == .done(reason: "session_limit", text: "Hi.", transcript: "Um, hi."))
        #expect(
            event(#"{"type":"dictation.error","error":{"code":"bad_request","message":"No."}}"#)
                == .failed(code: "bad_request", message: "No."))
        #expect(event(#"{"type":"dictation.new"}"#) == .other)
    }

    @Test func nearsTheLimitByAudioOrOpenTime() {
        #expect(!SpeechifyDictation.isNearLimit(audioBytes: 269 * 32_000, openSeconds: 269))
        #expect(SpeechifyDictation.isNearLimit(audioBytes: 270 * 32_000, openSeconds: 0))
        #expect(SpeechifyDictation.isNearLimit(audioBytes: 0, openSeconds: 270))
    }

    @Test func framesKeepAllAudio() {
        let pcm = Data((0..<70_000).map { UInt8($0 % 251) })
        #expect(SpeechifyDictation.frames(of: pcm).map(\.count) == [32_000, 32_000, 6_000])
        #expect(SpeechifyDictation.frames(of: pcm).reduce(Data(), +) == pcm)
        #expect(SpeechifyDictation.frames(of: Data()).isEmpty)
    }

    @Test func readsSamplesPastExtraWAVChunks() throws {
        let samples = Data([1, 2, 3, 4])
        #expect(try SpeechifyDictation.pcm(fromWAV: wav(samples)) == samples)
        #expect(try SpeechifyDictation.pcm(fromWAV: wav(samples, declaredSize: 0)) == samples)
        #expect(throws: LLMKitError.self) { try SpeechifyDictation.pcm(fromWAV: wav(samples, rate: 44_100)) }
        #expect(throws: LLMKitError.self) { try SpeechifyDictation.pcm(fromWAV: Data("not audio".utf8)) }
    }

    @Test func splitsLongAudioInSilenceWithoutLosingSamples() {
        // 4 seconds of tone with silence from 2.0 to 2.5 seconds.
        let samples = (0..<64_000).map { (32_000..<40_000).contains($0) ? Int16(0) : Int16($0 % 2 == 0 ? 9_000 : -9_000) }
        let pcm = samples.withUnsafeBytes { Data($0) }
        let pieces = SpeechifyDictation.pieces(of: pcm, maximumBytes: 96_000, searchBytes: 64_000)
        #expect(pieces.count == 2)
        #expect((64_000...80_000).contains(pieces[0].count))
        #expect(pieces.reduce(Data(), +) == pcm)
        #expect(SpeechifyDictation.pieces(of: Data()) == [Data()])
    }

    private func wav(_ samples: Data, rate: UInt32 = 16_000, declaredSize: UInt32? = nil) -> Data {
        func bytes<T: FixedWidthInteger>(_ value: T) -> Data { withUnsafeBytes(of: value.littleEndian) { Data($0) } }
        var data = Data("RIFF".utf8) + bytes(UInt32(0)) + Data("WAVE".utf8)
        data += Data("fmt ".utf8) + bytes(UInt32(16)) + bytes(UInt16(1)) + bytes(UInt16(1)) + bytes(rate)
        data += bytes(rate * 2) + bytes(UInt16(2)) + bytes(UInt16(16))
        data += Data("FLLR".utf8) + bytes(UInt32(3)) + Data([0, 0, 0, 0])
        return data + Data("data".utf8) + bytes(declaredSize ?? UInt32(samples.count)) + samples
    }
}
