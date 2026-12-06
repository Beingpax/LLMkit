import Foundation
import Testing

@testable import LLMkit

struct OpenRouterTranscriptionTests {
    @Test func normalizedKeytermsTrimsDeduplicatesAndEnforcesLimits() {
        let longTerm = String(repeating: "a", count: 101)
        let exactLimitTerm = String(repeating: "b", count: 100)
        let input = [
            "  VoiceInk  ",
            "",
            "   ",
            "voiceink",
            "OpenRouter",
            longTerm,
            exactLimitTerm,
            "Soniox",
        ]

        let normalized = OpenRouterTranscriptionClient.normalizedKeyterms(input, maxItems: 3)
        #expect(normalized == ["VoiceInk", "OpenRouter", exactLimitTerm])
    }

    @Test func normalizedKeytermsHandlesNonASCIIAndUTF16Boundaries() {
        // Each emoji uses 2 UTF-16 code units, so 50 fit within 100 and 51 exceed it.
        let exactUTF16LimitEmoji = String(repeating: "😀", count: 50)
        let overUTF16LimitEmoji = String(repeating: "😀", count: 51)
        let exactKoreanLimit = String(repeating: "가", count: 100)
        let overKoreanLimit = String(repeating: "가", count: 101)

        let normalized = OpenRouterTranscriptionClient.normalizedKeyterms([
            "한국어용어",
            exactUTF16LimitEmoji,
            overUTF16LimitEmoji,
            exactKoreanLimit,
            overKoreanLimit,
        ])

        #expect(normalized == ["한국어용어", exactUTF16LimitEmoji, exactKoreanLimit])
    }

    @Test func normalizedKeytermsClampsToDefaultMaximumAndHandlesNonPositiveCap() {
        let terms = (0..<1_050).map { "term-\($0)" }
        #expect(OpenRouterTranscriptionClient.normalizedKeyterms(terms).count == 1_000)
        #expect(OpenRouterTranscriptionClient.normalizedKeyterms(terms, maxItems: 5_000).count == 1_000)
        #expect(OpenRouterTranscriptionClient.normalizedKeyterms(terms, maxItems: 0).isEmpty)
        #expect(OpenRouterTranscriptionClient.normalizedKeyterms(terms, maxItems: -5).isEmpty)
    }

    @Test func multipartFormSerializesKeytermsLanguageAndPrompt() throws {
        let form = OpenRouterTranscriptionClient.buildMultipartForm(
            audioData: Data("wav".utf8),
            fileName: "sample.wav",
            model: "mistralai/voxtral-small-transcribe-3-0",
            language: "ko",
            keyterms: ["VoiceInk", "OpenRouter"],
            prompt: "VoiceInk, OpenRouter",
            boundary: "test-boundary"
        )
        let body = try #require(String(data: form.data, encoding: .utf8))

        #expect(body.contains("name=\"file\"; filename=\"sample.wav\""))
        #expect(body.contains("name=\"model\"\r\n\r\nmistralai/voxtral-small-transcribe-3-0\r\n"))
        #expect(body.contains("name=\"language\"\r\n\r\nko\r\n"))
        #expect(body.contains("name=\"keyterms[]\"\r\n\r\nVoiceInk\r\n"))
        #expect(body.contains("name=\"keyterms[]\"\r\n\r\nOpenRouter\r\n"))
        #expect(body.contains("name=\"prompt\"\r\n\r\nVoiceInk, OpenRouter\r\n"))
    }

    @Test func multipartFormOmitsAutoLanguageAndEmptyOptionalFields() throws {
        let form = OpenRouterTranscriptionClient.buildMultipartForm(
            audioData: Data("wav".utf8),
            fileName: "sample.wav",
            model: "openai/whisper-large-v3",
            language: "auto",
            keyterms: ["  "],
            prompt: "   ",
            boundary: "test-boundary"
        )
        let body = try #require(String(data: form.data, encoding: .utf8))

        #expect(!body.contains("name=\"language\""))
        #expect(!body.contains("name=\"keyterms[]\""))
        #expect(!body.contains("name=\"prompt\""))
    }

    @Test func mergeTranscriptionCapabilitiesPopulatesKeytermsAndPreservesUnlistedModels() throws {
        let baseCatalog = [
            OpenRouterModel(id: "assemblyai/universal-3-6-pro", name: "AssemblyAI"),
            OpenRouterModel(id: "mistralai/voxtral-small-transcribe-3-0", name: "Voxtral"),
            OpenRouterModel(id: "openai/whisper-large-v3-turbo", name: "Whisper Turbo"),
            OpenRouterModel(id: "fish-audio/transcribe-2-pro:free", name: "Fish Free"),
        ]

        let capabilitiesJSON = """
        {
          "data": [
            {
              "id": "assemblyai/universal-3-6-pro",
              "output_modalities": [
                {
                  "type": "transcription",
                  "supported_parameters": {
                    "response_format": { "type": "enum", "values": ["json"] },
                    "keyterms": { "type": "array", "max_items": 100 }
                  }
                }
              ]
            },
            {
              "id": "mistralai/voxtral-small-transcribe-3-0",
              "output_modalities": [
                {
                  "type": "transcription",
                  "supported_parameters": {
                    "keyterms": { "type": "array", "max_items": 1000 }
                  }
                }
              ]
            },
            {
              "id": "openai/whisper-large-v3-turbo",
              "output_modalities": [
                {
                  "type": "transcription",
                  "supported_parameters": {
                    "response_format": { "type": "enum", "values": ["json", "verbose_json"] }
                  }
                }
              ]
            }
          ]
        }
        """

        let merged = try OpenRouterClient.mergeTranscriptionCapabilities(
            into: baseCatalog,
            from: Data(capabilitiesJSON.utf8)
        )

        #expect(merged.map(\.id) == baseCatalog.map(\.id))
        #expect(merged[0].transcription == OpenRouterTranscriptionCapabilities(supportsKeyterms: true, maxKeyterms: 100))
        #expect(merged[1].transcription == OpenRouterTranscriptionCapabilities(supportsKeyterms: true, maxKeyterms: 1_000))
        #expect(merged[2].transcription == OpenRouterTranscriptionCapabilities(supportsKeyterms: false, maxKeyterms: nil))
        #expect(merged[3].transcription == OpenRouterTranscriptionCapabilities(supportsKeyterms: false, maxKeyterms: nil))
    }

    @Test func openRouterModelDecodesLegacyCachedJSONWithoutTranscriptionField() throws {
        let legacyJSON = """
        {
          "id": "openai/whisper-1",
          "name": "OpenAI: Whisper",
          "supported_parameters": [],
          "architecture": {
            "input_modalities": ["audio"],
            "output_modalities": ["transcription"]
          }
        }
        """
        let model = try JSONDecoder().decode(OpenRouterModel.self, from: Data(legacyJSON.utf8))
        #expect(model.id == "openai/whisper-1")
        #expect(model.transcription == nil)
    }
}
