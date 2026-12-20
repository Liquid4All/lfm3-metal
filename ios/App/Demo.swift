import ReplayKit
import SwiftUI

// demo: chat.py's view of one question with DFlash2, and iOS's recording of the app's screen (ReplayKit) in
// Documents/lfm3/demo.mp4. iOS asks before it records: on the farm the UI test DemoReplayKit launches the demo and
// taps Record Screen.

struct DemoFiles: Decodable {  // demo.json, from ios/bench/demo_files.py
  let question: String
  let prompt: [Int32]
  let think_end: Int32
  let eos: Int32
}

/// Each token id's bytes, from vocab.bin: little-endian uint32 count, count + 1 offsets, then the bytes.
struct Vocab {
  private let data: Data
  private let n: Int

  init(_ url: URL) throws {
    data = try Data(contentsOf: url, options: .alwaysMapped)
    n = data.count >= 4 ? Vocab.word(data, 0) : 0
    guard n > 0, data.count >= 4 * (n + 2), data.count == 4 * (n + 2) + Vocab.word(data, n + 1) else {
      throw Failure(description: "vocab.bin is malformed")
    }
  }

  private static func word(_ d: Data, _ i: Int) -> Int {
    d.withUnsafeBytes { Int(UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: 4 * i, as: UInt32.self))) }
  }

  func bytes(_ t: Int32) -> Data {
    let i = Int(t), base = 4 * (n + 2)
    guard i >= 0, i < n else { return Data() }
    return data[(base + Vocab.word(data, i + 1))..<(base + Vocab.word(data, i + 2))]
  }
}

struct DemoFrame {
  var header = "", question = "", reasoning = "", answer = "", footer = ""
  var typed = 0
}

/// What the screen shows: the run's thread writes it, the screen reads it.
final class DemoText {
  private let lock = NSLock()
  private var header = "", question = "", reasoning = Data(), answer = Data(), answering = false, footer = ""
  private var typingFrom: CFTimeInterval?
  static let perChar = 0.03  // s, the question's typing

  func begin(header: String, question: String) { lock.withLock { (self.header, self.question) = (header, question) } }
  func startTyping() { lock.withLock { typingFrom = CACurrentMediaTime() } }
  func add(_ bytes: Data?) {  // nil: </think>
    lock.withLock {
      if let bytes { answering ? answer.append(bytes) : reasoning.append(bytes) } else { answering = true }
    }
  }
  func finish(_ line: String) { lock.withLock { footer = line } }

  func frame() -> DemoFrame {
    lock.withLock {
      let typed = typingFrom.map { min(question.count, Int((CACurrentMediaTime() - $0) / DemoText.perChar)) } ?? 0
      return DemoFrame(header: header, question: question, reasoning: utf8(reasoning).trimmingCharacters(in: .whitespacesAndNewlines),
                       answer: utf8(answer).trimmingCharacters(in: .whitespacesAndNewlines), footer: footer, typed: typed)
    }
  }
}

let demoText = DemoText()

/// The text so far, without a character whose bytes have not all arrived.
func utf8(_ d: Data) -> String {
  for cut in 0...min(3, d.count) {
    if let s = String(data: d.dropLast(cut), encoding: .utf8) { return s }
  }
  return String(decoding: d, as: UTF8.self)
}

struct DemoView: View {
  let frame: DemoFrame

  var lines: some View {
    VStack(alignment: .leading, spacing: 12) {
      Text(frame.header).foregroundStyle(.cyan)
      Text("> " + frame.question.prefix(frame.typed) + (frame.reasoning.isEmpty ? "▌" : "")).foregroundStyle(.white)
      if !frame.reasoning.isEmpty { Text(frame.reasoning).foregroundStyle(.gray) }
      if !frame.answer.isEmpty { Text(frame.answer).foregroundStyle(.white) }
      if !frame.footer.isEmpty { Text(frame.footer).foregroundStyle(.cyan) }
    }
    .font(.system(size: 13, design: .monospaced))
    .frame(maxWidth: .infinity, alignment: .leading)
  }

  var body: some View {
    ViewThatFits(in: .vertical) {
      lines.frame(maxHeight: .infinity, alignment: .top)
      lines.fixedSize(horizontal: false, vertical: true).frame(maxHeight: .infinity, alignment: .bottom)  // the latest text
    }
    .padding(.horizontal, 14).padding(.vertical, 60)
    .background(Color(red: 0.05, green: 0.06, blue: 0.09))
    .clipped()
  }
}

struct DemoScreen: View {
  var body: some View {
    TimelineView(.periodic(from: .now, by: 1.0 / 30)) { _ in DemoView(frame: demoText.frame()) }.ignoresSafeArea()
  }
}

/// A ReplayKit call on the main thread, waited for from the command's thread.
func replayKit(_ what: String, timeout: Double, _ call: @escaping (RPScreenRecorder, @escaping (Error?) -> Void) -> Void) throws {
  var failure: Error?
  let done = DispatchSemaphore(value: 0)
  DispatchQueue.main.async { call(RPScreenRecorder.shared()) { failure = $0; done.signal() } }
  guard done.wait(timeout: .now() + timeout) == .success else {
    throw Failure(description: "screen recording \(what): no answer in \(Int(timeout)) s")
  }
  if let failure { throw Failure(description: "screen recording \(what): \(failure)") }
}

let marketingNames = ["iPhone18,1": "iPhone 17 Pro", "iPhone19,2": "iPhone 18 Pro"]  // devicectl list devices

/// demo [--no-record] [run's flags]: demo.json's question with DFlash2, greedy, until the model ends its reply. The
/// result also goes to demo.txt, for a launch without a console.
func demo(_ args: [String]) throws -> String {
  let log = files.appendingPathComponent("demo.txt")
  do {
    let out = try demoRun(args)
    try out.write(to: log, atomically: true, encoding: .utf8)
    return out
  } catch {
    try? "lfm: \(error)".write(to: log, atomically: true, encoding: .utf8)
    throw error
  }
}

func demoRun(_ args: [String]) throws -> String {
  guard !args.contains("--vl") else { throw Failure(description: "demo runs the text model only") }
  let record = !args.contains("--no-record")
  let d = try JSONDecoder().decode(DemoFiles.self, from: Data(contentsOf: files.appendingPathComponent("demo.json")))
  let vocab = try Vocab(files.appendingPathComponent("vocab.bin"))
  let o = try Options(["--draft", "--eos", String(d.eos), "-n", "4096"] + args.filter { $0 != "--no-record" })
  let device = environment()["device"] as? String ?? "?"
  demoText.begin(header: "LFM3-1.7B with DFlash2 on an \(marketingNames[device] ?? device)", question: d.question)
  let video = files.appendingPathComponent("demo.mp4")
  if record, FileManager.default.fileExists(atPath: video.path) { try FileManager.default.removeItem(at: video) }
  let stop = { try replayKit("stop", timeout: 60) { $0.stopRecording(withOutput: video, completionHandler: $1) } }

  var recording = false
  let r: Run
  do {
    r = try runOnce(o, prompt: d.prompt, echo: false, onToken: { t in demoText.add(t == d.think_end ? nil : vocab.bytes(t)) }) {
      if record {
        try replayKit("start", timeout: 300) { recorder, done in
          recorder.isMicrophoneEnabled = false
          recorder.startRecording(handler: done)
        }
        recording = true
      }
      demoText.startTyping()
      Thread.sleep(forTimeInterval: Double(d.question.count) * DemoText.perChar + 0.7)
    }
  } catch {
    if recording { try? stop() }  // a playable video up to the failure
    throw error
  }
  let s = r.stats
  var parts = [String(format: "prefill %.0f tok/s", Double(s.prompt_tokens) / s.prefill_ms * 1e3)]
  if s.tokens > 1 { parts.append(String(format: "decode %.1f tok/s", Double(s.tokens - 1) / s.decode_ms * 1e3)) }
  if s.cycles > 0 { parts.append(String(format: "accepted per pass %.2f", Double(s.accepted) / Double(s.cycles))) }
  demoText.finish(parts.joined(separator: ", "))
  Thread.sleep(forTimeInterval: 3)

  var tail = "video: not recorded"
  if record {
    do { try stop(); tail = "video: \(video.path)" } catch { tail = "video: \(error)" }
  }
  return (r.lines + ["record: " + (try json(r.record)), tail]).joined(separator: "\n")
}
