import Foundation
import Network
import Testing

@testable import LLMkit

struct AssemblyAIStreamingTests {
    /// Canceling a recording disconnects while audio is still being sent and transcripts are still arriving.
    /// This used to crash the process, so there is nothing else to expect.
    @Test(.timeLimit(.minutes(1)))
    func disconnectWhileAudioIsBeingSent() async throws {
        let server = try await AssemblyAIServer()
        defer { server.stop() }

        var interruptedSends = 0
        for _ in 0..<50 {
            let client = AssemblyAIStreamingClient(endpoint: server.endpoint)
            try await client.connect(apiKey: "key", model: "model", language: nil)
            let sending = Task {
                try? await client.sendAudioChunk(Data(count: 1_600_000))
                return ContinuousClock.now
            }
            await client.waitForFirstTurn()
            let disconnectedAt = ContinuousClock.now
            await client.disconnect()
            if await sending.value > disconnectedAt { interruptedSends += 1 }
        }
        // Otherwise all audio was sent before the disconnects and the test proves nothing.
        #expect(interruptedSends > 0)
    }

    /// While `disconnect()` waits for a stalled connection, AssemblyAI can still send a turn and end the session.
    @Test(.timeLimit(.minutes(1)))
    func messagesDuringDisconnectAreIgnored() async throws {
        let server = try await AssemblyAIServer(pausesAfterFirstChunk: true)
        defer { server.stop() }
        let client = AssemblyAIStreamingClient(endpoint: server.endpoint)
        try await client.connect(apiKey: "key", model: "model", language: nil)
        let sending = Task { try? await client.sendAudioChunk(Data(count: 4_000_000)) }
        await client.waitForFirstTurn()
        try await Task.sleep(for: .milliseconds(300))  // The audio fills the socket's buffer.

        let disconnecting = Task { await client.disconnect() }
        try await Task.sleep(for: .milliseconds(100))
        server.endSessions()
        try await Task.sleep(for: .milliseconds(100))
        server.resumeReading()
        await disconnecting.value
        await sending.value

        var lateEvents: [StreamingTranscriptionEvent] = []
        for await event in client.transcriptionEvents { lateEvents.append(event) }
        #expect(lateEvents.isEmpty)
        // An empty transcript would mean that nothing was said.
        let transcript = await client.finalizationEvents.first { _ in true }
        #expect(transcript == nil)
    }

    @Test(.timeLimit(.minutes(1)))
    func allAudioArrivesInOrderBeforeTheEnd() async throws {
        let server = try await AssemblyAIServer()
        defer { server.stop() }
        let client = AssemblyAIStreamingClient(endpoint: server.endpoint)
        try await client.connect(apiKey: "key", model: "model", language: nil)

        let audio = Data((0..<10_000).map { UInt8($0 % 251) })
        for start in stride(from: 0, to: audio.count, by: 1_024) {
            try await client.sendAudioChunk(audio[start..<min(start + 1_024, audio.count)])
        }
        try await client.commit()
        let transcript = await client.finalizationEvents.first { _ in true }
        await client.disconnect()

        // The last chunk is padded with silence to the 1,600 bytes the API requires.
        #expect(server.audio.map(\.count) == Array(repeating: 1_600, count: 7))
        #expect(server.audio.reduce(Data(), +) == audio + Data(count: 1_200))
        #expect(transcript == "1 2 3 4 5 6 7")
    }
}

extension AssemblyAIStreamingClient {
    fileprivate func waitForFirstTurn() async {
        for await case .committed in transcriptionEvents { return }
    }
}

/// Stands in for AssemblyAI: answers every audio chunk with a turn that holds its number.
private final class AssemblyAIServer: @unchecked Sendable {
    private let listener: NWListener
    private let lock = NSLock()
    private let pausesAfterFirstChunk: Bool
    private var received: [Data] = []
    private var paused: [NWConnection] = []

    var endpoint: String { "ws://127.0.0.1:\(listener.port?.rawValue ?? 0)" }
    /// The audio chunks of all connections, in the order they arrived.
    var audio: [Data] { lock.withLock { received } }

    init(pausesAfterFirstChunk: Bool = false) async throws {
        self.pausesAfterFirstChunk = pausesAfterFirstChunk
        let parameters = NWParameters.tcp
        parameters.requiredLocalEndpoint = .hostPort(host: .ipv4(.loopback), port: .any)
        parameters.defaultProtocolStack.applicationProtocols.insert(NWProtocolWebSocket.Options(), at: 0)
        listener = try NWListener(using: parameters)
        listener.newConnectionHandler = { [weak self] connection in
            connection.start(queue: .global())
            Self.send(#"{"type":"Begin"}"#, to: connection)
            self?.receive(from: connection, turn: 1)
        }
        let states = AsyncStream<NWListener.State> { continuation in
            listener.stateUpdateHandler = { continuation.yield($0) }
        }
        listener.start(queue: .global())
        for await state in states {
            if case .ready = state { return }
            if case .failed(let error) = state { throw error }
        }
    }

    func stop() { listener.cancel() }

    /// Ends the paused sessions, as AssemblyAI does when one runs too long.
    func endSessions() {
        for connection in lock.withLock({ paused }) {
            Self.send(#"{"type":"Turn","turn_order":2,"end_of_turn":false,"transcript":"late"}"#, to: connection)
            Self.send(#"{"type":"Termination"}"#, to: connection)
        }
    }

    func resumeReading() {
        for connection in lock.withLock({ paused }) { receive(from: connection, turn: 2) }
    }

    private func receive(from connection: NWConnection, turn: Int) {
        connection.receiveMessage { [weak self] content, _, _, error in
            guard let self, let content, error == nil else { return connection.cancel() }
            if content == Data(#"{"type":"Terminate"}"#.utf8) {
                return Self.send(#"{"type":"Termination"}"#, to: connection)
            }
            lock.withLock { received.append(content) }
            Self.send(
                #"{"type":"Turn","turn_order":\#(turn),"end_of_turn":true,"transcript":"\#(turn)"}"#, to: connection)
            if pausesAfterFirstChunk && turn == 1 {
                lock.withLock { paused.append(connection) }
            } else {
                receive(from: connection, turn: turn + 1)
            }
        }
    }

    private static func send(_ message: String, to connection: NWConnection) {
        let text = NWConnection.ContentContext(
            identifier: "text", metadata: [NWProtocolWebSocket.Metadata(opcode: .text)])
        connection.send(content: Data(message.utf8), contentContext: text, completion: .idempotent)
    }
}
