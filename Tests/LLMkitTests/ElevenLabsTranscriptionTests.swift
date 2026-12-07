import Foundation
import Testing

@testable import LLMkit

struct ElevenLabsTranscriptionTests {
    private let endpoint = URL(string: "/realtime")!

    @Test func multipartFormSerializesNoVerbatim() throws {
        let defaultForm = ElevenLabsClient.buildMultipartForm(
            audioData: Data(), fileName: "sample.wav", model: "scribe_v2",
            language: nil, customVocabulary: []
        )
        let verbatimForm = ElevenLabsClient.buildMultipartForm(
            audioData: Data(), fileName: "sample.wav", model: "scribe_v2",
            language: nil, customVocabulary: [], noVerbatim: false
        )

        let defaultBody = try #require(String(data: defaultForm.data, encoding: .utf8))
        let verbatimBody = try #require(String(data: verbatimForm.data, encoding: .utf8))
        #expect(defaultBody.contains("name=\"no_verbatim\"\r\n\r\ntrue\r\n"))
        #expect(verbatimBody.contains("name=\"no_verbatim\"\r\n\r\nfalse\r\n"))
    }

    @Test func streamingURLSerializesNoVerbatim() throws {
        let defaultURL = try ElevenLabsConnection.streamingURL(
            endpoint: endpoint, model: "scribe_v2_realtime", language: nil, terms: []
        )
        let verbatimURL = try ElevenLabsConnection.streamingURL(
            endpoint: endpoint, model: "scribe_v2_realtime", language: nil, terms: [], noVerbatim: false
        )

        #expect(URLComponents(url: defaultURL, resolvingAgainstBaseURL: false)?.queryItems?.contains(
            URLQueryItem(name: "no_verbatim", value: "true")
        ) == true)
        #expect(URLComponents(url: verbatimURL, resolvingAgainstBaseURL: false)?.queryItems?.contains(
            URLQueryItem(name: "no_verbatim", value: "false")
        ) == true)
    }

    @Test func streamingKeytermsAccept100TermsAndDropThe101st() throws {
        let terms = (0..<100).map { "term-\($0)" }

        #expect(try streamingKeyterms(terms) == terms)
        #expect(try streamingKeyterms(terms + ["extra"]) == terms)
    }

    @Test func streamingKeytermsAccept1000CharactersAndReject1001() throws {
        let firstTerm = String(repeating: "界", count: 999)
        let exactLimit = [firstTerm, "😀"]

        #expect(try streamingKeyterms(exactLimit) == exactLimit)
        #expect(try streamingKeyterms(exactLimit + ["x"]) == exactLimit)
        #expect(try streamingKeyterms([firstTerm + "😀x", "valid"]) == ["valid"])
        #expect(try streamingKeyterms([firstTerm, "too long", "😀"]) == exactLimit)
    }

    @Test func streamingKeytermsSanitizeAndRoundTripThroughTheQuery() throws {
        let term = "C++ & café=東京 #1?"
        let url = try ElevenLabsConnection.streamingURL(
            endpoint: endpoint, model: "scribe_v2_realtime", language: nil,
            terms: ["  \(term)  ", term.lowercased(), "", "[unsupported]", "مرحبا"]
        )
        let components = try #require(URLComponents(url: url, resolvingAgainstBaseURL: false))
        let encodedQuery = try #require(components.percentEncodedQuery)
        let keyterms = components.queryItems?.filter { $0.name == "keyterms" }.compactMap(\.value)

        #expect(keyterms == [term, "مرحبا"])
        #expect(encodedQuery.contains("keyterms=C%2B%2B%20%26%20caf%C3%A9%3D"))
    }

    private func streamingKeyterms(_ terms: [String]) throws -> [String] {
        let url = try ElevenLabsConnection.streamingURL(
            endpoint: endpoint, model: "scribe_v2_realtime", language: nil, terms: terms
        )
        let items = try #require(URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems)
        return items.filter { $0.name == "keyterms" }.compactMap(\.value)
    }
}
