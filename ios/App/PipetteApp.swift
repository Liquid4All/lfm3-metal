import Metal
import SwiftUI
import UIKit
import os

// The Mac makes these files and devicectl copies them in (ios/README.md): model.bin, draft.bin, prompt.txt for run,
// prompts.txt for bench, demo.json and vocab.bin for demo. bench writes bench.jsonl here, demo demo.mp4.
let files = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("lfm3")

struct Failure: Error, CustomStringConvertible { let description: String }

// The CLI's flags; the model and the drafter are the files above.
struct Options {
  let args: [String]
  var draft = false, warmup = false, skipThermal = false, vl = false
  var maxWait = 300  // readiness, seconds
  var n: Int32 = 128, ctx: Int32 = 4096, nodes: Int32 = 15, topK: Int32 = 50
  var eos: Int32 = 124900  // <|im_end|>
  var temp: Float = 0, penalty: Float = 1
  var seed: UInt32 = 0

  init(_ args: [String]) throws {
    self.args = args
    var it = args.makeIterator()
    func value<T: LosslessStringConvertible>(_ flag: String) throws -> T {
      guard let s = it.next(), let v = T(s) else { throw Failure(description: "\(flag) needs a value") }
      return v
    }
    while let a = it.next() {
      switch a {
      case "--draft": draft = true
      case "--vl": vl = true
      case "--warmup": warmup = true
      case "--skip-thermal": skipThermal = true
      case "--max-wait": maxWait = try value(a)
      case "-n": n = try value(a)
      case "--ctx": ctx = try value(a)
      case "--eos": eos = try value(a)
      case "--nodes": nodes = try value(a)
      case "--temp": temp = try value(a)
      case "--top-k": topK = try value(a)
      case "--seed": seed = try value(a)
      case "--repeat-penalty": penalty = try value(a)
      default: throw Failure(description: "unknown argument \(a)")
      }
    }
  }
}

/// The footprint now and its peak since launch, in MiB.
func footprint() -> (now: UInt64, peak: UInt64)? {
  var info = task_vm_info_data_t()
  var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
  let kr = withUnsafeMutablePointer(to: &info) {
    $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
  }
  return kr == KERN_SUCCESS ? (info.phys_footprint >> 20, UInt64(info.ledger_phys_footprint_peak) >> 20) : nil
}

func memory() -> String {
  guard let f = footprint() else { return "memory: task_info failed" }
  return "memory: footprint \(f.now) MiB, peak \(f.peak) MiB, available \(os_proc_available_memory() >> 20) MiB"
}

func gpuLine() -> String {
  let gpu = MTLCreateSystemDefaultDevice()
  return "gpu: \(gpu?.name ?? "none"), Apple10 \(gpu?.supportsFamily(.apple10) ?? false), Apple11 \(gpu?.supportsFamily(.apple11) ?? false)"
}

#if DEBUG
let configuration = "Debug"
#else
let configuration = "Release"
#endif

/// What every record carries about the build and the device.
func environment() -> [String: Any] {
  var u = utsname()
  uname(&u)
  let model = withUnsafeBytes(of: &u.machine) { String(cString: $0.bindMemory(to: CChar.self).baseAddress!) }
  return ["commit": Bundle.main.object(forInfoDictionaryKey: "LFMCommit") as? String ?? "unknown", "configuration": configuration,
          "device": model, "ios": ProcessInfo.processInfo.operatingSystemVersionString,
          "gpu": MTLCreateSystemDefaultDevice()?.name ?? "none", "low_power": ProcessInfo.processInfo.isLowPowerModeEnabled]
}

func json(_ object: [String: Any]) throws -> String {
  String(decoding: try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]), as: UTF8.self)
}

final class Tokens {
  var ids: [Int32] = []
  let echo: Bool
  var onToken: ((Int32) -> Void)?
  init(echo: Bool) { self.echo = echo }
}

struct Run {
  let lines: [String]
  let record: [String: Any]  // run.py's n, seconds, cycles and tokens, and what explains them
  let stats: lfm_stats
}

/// A picture as lfm.py's picture() writes it: uint8 RGB [h][w][3], and the processor's grid hb x wb.
struct Picture {
  let rgb: [UInt8]
  let w, h, hb, wb: Int32
}

/// vl-pictures.txt: one "FILE W H HB WB" a line, FILE in Documents/lfm3, in prompt order.
func pictures() throws -> [Picture] {
  try String(contentsOf: files.appendingPathComponent("vl-pictures.txt"), encoding: .utf8).split(separator: "\n").map { line in
    let f = line.split(separator: " ")
    guard f.count == 5, let w = Int32(f[1]), let h = Int32(f[2]), let hb = Int32(f[3]), let wb = Int32(f[4]),
          (1...65536).contains(w), (1...65536).contains(h) else {  // the engine's limits, before w * h * 3
      throw Failure(description: "vl-pictures.txt: \(line)")
    }
    let rgb = [UInt8](try Data(contentsOf: files.appendingPathComponent(String(f[0]))))
    guard rgb.count == Int(w) * Int(h) * 3 else { throw Failure(description: "\(f[0]) is not \(w) x \(h) x 3 bytes") }
    return Picture(rgb: rgb, w: w, h: h, hb: hb, wb: wb)
  }
}

// One run as the CLI makes it: the charger, the gate, the model loaded, the gate again, the prompt decoded.
// --vl: LFM3-VL (vl-model.bin, vl-draft.bin, vision.bin) with pictures.
func runOnce(_ o: Options, prompt: [Int32], pictures: [Picture] = [], echo: Bool, onToken: ((Int32) -> Void)? = nil,
             beforeGenerate: () throws -> Void = {}) throws -> Run {
  let started = ISO8601DateFormatter().string(from: Date())
  let P = Int32(prompt.count), errLen = 1024
  var err = [CChar](repeating: 0, count: errLen)
  let draft = o.draft ? files.appendingPathComponent(o.vl ? "vl-draft.bin" : "draft.bin").path : nil
  let power = try waitForExternalPower(maxWait: .seconds(o.maxWait))
  say("power: " + powerWord(power))
  let gate = { try waitUntilReady(maxWait: .seconds(o.maxWait), skipThermal: o.skipThermal) }
  let beforeLoad = try gate()
  say(String(format: "readiness before load: ready after %.0f s, ", beforeLoad.waited) + beforeLoad.summary(skipThermal: o.skipThermal))
  let ctx = max(Int(o.ctx), Int(P) + Int(o.n) + 64)
  guard ctx <= Int(Int32.max) - 64 else { throw Failure(description: "-n and --ctx: at most \(Int32.max - 64) positions") }
  let t0 = ContinuousClock.now
  let model = files.appendingPathComponent(o.vl ? "vl-model.bin" : "model.bin").path
  guard let e = lfm_open(model, draft, Int32(ctx), P, o.nodes, &err, errLen) else { throw Failure(description: String(cString: err)) }
  defer { lfm_close(e) }
  if o.vl, lfm_open_vision(e, files.appendingPathComponent("vision.bin").path, Bundle.main.resourcePath, &err, errLen) != 0 {
    throw Failure(description: String(cString: err))
  }
  let loadMs = (ContinuousClock.now - t0) / .milliseconds(1)
  let loaded = footprint()
  let beforeRun = try gate()
  say(String(format: "readiness before run: ready after %.0f s, ", beforeRun.waited) + beforeRun.summary(skipThermal: o.skipThermal))
  var s = lfm_stats()
  let tokens = Tokens(echo: echo)
  tokens.onToken = onToken
  try beforeGenerate()
  let pixels = pictures.map { p in
    let m = UnsafeMutablePointer<UInt8>.allocate(capacity: p.rgb.count)
    m.initialize(from: p.rgb, count: p.rgb.count)
    return m
  }
  defer { pixels.forEach { $0.deallocate() } }
  let pics = zip(pictures, pixels).map { lfm_picture(rgb: $1, w: $0.w, h: $0.h, hb: $0.hb, wb: $0.wb) }
  let rc = withExtendedLifetime(tokens) {
    lfm_generate(e, prompt, P, pics, Int32(pics.count), o.n, o.eos, o.nodes, o.temp, o.topK, o.seed, o.penalty,
                 o.warmup ? 1 : 0, { t, user in
      let box = Unmanaged<Tokens>.fromOpaque(user!).takeUnretainedValue()
      box.ids.append(t)
      if box.echo { print(t) }
      box.onToken?(t)
    }, Unmanaged.passUnretained(tokens).toOpaque(), &s, &err, errLen)
  }
  guard rc == 0 else { throw Failure(description: String(cString: err)) }
  let after = Reading.now()
  let peak = footprint()

  var lines = [gpuLine(), "power: " + powerWord(power),
               String(format: "load: %.0f ms, footprint ", loadMs) + (loaded.map { "\($0.now) MiB" } ?? "unreadable"),
               String(format: "prefill: %d tokens in %.1f ms (%.0f tok/s)", s.prompt_tokens, s.prefill_ms, Double(s.prompt_tokens) / s.prefill_ms * 1e3)]
  if !pictures.isEmpty {  // the CLI's line, which chat.py reads
    let features = pictures.reduce(0) { $0 + Int($1.hb / 32) * Int($1.wb / 32) }
    lines.insert(String(format: "vision: %d pictures, %d features in %.1f ms", pictures.count, features, s.vision_ms), at: 3)
  }
  if s.tokens > 1 {
    lines.append(String(format: "decode:  %d tokens in %.1f ms (%.1f tok/s)", s.tokens - 1, s.decode_ms, Double(s.tokens - 1) / s.decode_ms * 1e3))
  }
  if o.draft {
    let c = Double(max(s.cycles, 1))
    lines.append(String(format: "speculative: %d cycles, %.2f tokens per verify; per cycle %.3f ms wall, %.3f ms GPU",
                        s.cycles, Double(s.accepted) / c, s.decode_ms / c, s.gpu_ms / c))
  }
  lines.append("after run: " + after.summary())
  lines.append(memory())

  var record = environment()
  record.merge([
    "started": started, "flags": o.args.joined(separator: " "), "power": powerWord(power),
    "tokens": tokens.ids.map(Int.init), "n": Int(max(s.tokens - 1, 0)), "seconds": s.tokens > 1 ? s.decode_ms / 1e3 : 0.0,
    "cycles": Int(s.cycles), "accepted": Int(s.accepted), "gpu_ms": s.gpu_ms,
    "prompt_tokens": Int(s.prompt_tokens), "prefill_ms": s.prefill_ms, "load_ms": loadMs,
    "pictures": pictures.count, "vision_ms": s.vision_ms,
    "footprint_loaded_mib": loaded.map { Int($0.now) } ?? NSNull(), "peak_since_launch_mib": peak.map { Int($0.peak) } ?? NSNull(),
    "gate_before_load": beforeLoad.record, "gate_before_run": beforeRun.record, "after_run": after.record,
  ]) { $1 }
  return Run(lines: lines, record: record, stats: s)
}

func promptIds(_ text: Substring) throws -> [Int32] {
  try text.split(separator: ",").map {
    guard let t = Int32($0.trimmingCharacters(in: .whitespacesAndNewlines)) else { throw Failure(description: "a prompt id: \($0)") }
    return t
  }
}

func run(_ args: [String]) throws -> String {
  let o = try Options(args)
  let text = try String(contentsOf: files.appendingPathComponent(o.vl ? "vl-prompt.txt" : "prompt.txt"), encoding: .utf8)
  let r = try runOnce(o, prompt: try promptIds(Substring(text)), pictures: o.vl ? try pictures() : [], echo: true)
  return (r.lines + ["record: " + (try json(r.record))]).joined(separator: "\n")
}

// bench/README.md's three setups (bench/run.py), interleaved per prompt, with the model card's sampling.
let card = ["--temp", "0.1", "--top-k", "50", "--repeat-penalty", "1.1", "--seed", "1"]
let setups = [("plain-card", card), ("dflash2", ["--draft"]), ("dflash2-card", ["--draft"] + card)]

/// prompts.txt (ios/bench/phone_prompts.py) through the setups, one run.py record a line in bench.jsonl. Runs already
/// in it are skipped, so a stopped bench resumes. --per N: the first N prompts of each set; --out NAME: another file
/// than bench.jsonl; other flags go to each run.
func bench(_ args: [String]) throws -> String {
  guard !args.contains("--vl") else { throw Failure(description: "bench runs the text model only") }
  var per = Int.max, name = "bench.jsonl", extra: [String] = []
  var it = args.makeIterator()
  while let a = it.next() {
    switch a {
    case "--per":
      guard let v = it.next().flatMap(Int.init) else { throw Failure(description: "--per needs a value") }
      per = v
    case "--out":
      guard let v = it.next() else { throw Failure(description: "--out needs a value") }
      name = v
    default: extra.append(a)
    }
  }
  let out = files.appendingPathComponent(name)
  let done = Set((try? String(contentsOf: out, encoding: .utf8))?.split(separator: "\n").compactMap { line -> String? in
    guard let r = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else { return nil }
    return "\(r["id"] ?? "")|\(r["setup"] ?? "")"
  } ?? [])
  var perSet: [String: Int] = [:], ran = 0
  let handle = try { () throws -> FileHandle in
    if !FileManager.default.fileExists(atPath: out.path) { FileManager.default.createFile(atPath: out.path, contents: nil) }
    return try FileHandle(forWritingTo: out)
  }()
  defer { try? handle.close() }
  try handle.seekToEnd()
  for line in try String(contentsOf: files.appendingPathComponent("prompts.txt"), encoding: .utf8).split(separator: "\n") {
    let parts = line.split(separator: " ", maxSplits: 2)
    guard parts.count == 3 else { throw Failure(description: "prompts.txt: \(line.prefix(40))") }
    let (set, id) = (String(parts[0]), String(parts[1]))
    perSet[set, default: 0] += 1
    guard perSet[set]! <= per else { continue }
    let prompt = try promptIds(parts[2])
    for (name, flags) in setups where !done.contains("\(id)|\(name)") {
      // run.py's engine call: up to 8192 reply tokens in a 10240-token context
      let r = try runOnce(try Options(flags + ["-n", "8192", "--ctx", "10240"] + extra), prompt: prompt, echo: false)
      var record = r.record
      record.merge(["set": set, "id": id, "setup": name]) { $1 }
      try handle.write(contentsOf: Data((try json(record) + "\n").utf8))
      ran += 1
      let n = Int(max(r.stats.tokens - 1, 0)), cycles = Int(r.stats.cycles)
      say("\(set) \(id) \(name) \(n) tokens" + (n > 0 ? String(format: ", %.1f tok/s", Double(n) / r.stats.decode_ms * 1e3) : "")
          + (cycles > 0 ? String(format: " (%.2f a verify)", Double(n) / Double(cycles)) : ""))
    }
  }
  return "bench: \(ran) runs added, \(done.count) there before, in \(out.path)"
}

// What a run needs, read without running: the build, the files, the charger, the readiness criteria once, memory.
func status() -> String {
  let sizes = ["model.bin", "draft.bin", "prompt.txt", "prompts.txt", "bench.jsonl", "vl-model.bin", "vl-draft.bin", "vision.bin",
               "vl-prompt.txt", "vl-pictures.txt"].map { name in
    let attrs = try? FileManager.default.attributesOfItem(atPath: files.appendingPathComponent(name).path)
    return "\(name) " + ((attrs?[.size] as? Int64).map { ByteCountFormatter.string(fromByteCount: $0, countStyle: .binary) } ?? "missing")
  }
  let env = environment()
  return ["build: \(env["commit"]!) \(configuration), \(env["device"]!), \(env["ios"]!), low power \(env["low_power"]!)",
          "files: " + sizes.joined(separator: ", "), gpuLine(), "power: " + powerWord(batteryState()),
          "readiness now: " + Reading.now().summary(), memory()]
    .joined(separator: "\n")
}

let commands = ["status", "run", "bench", "demo", "clean"]

// The same commands from devicectl and from the screen, off the main thread: status, run, bench and demo wait.
func command(_ name: String, _ args: [String]) throws -> String {
  DispatchQueue.main.sync { UIApplication.shared.isIdleTimerDisabled = true }  // a lock would suspend a wait or a run
  defer { DispatchQueue.main.sync { UIApplication.shared.isIdleTimerDisabled = false } }
  switch name {
  case "status": return status()
  case "run": return try run(args)
  case "bench": return try bench(args)
  case "demo": return try demo(args)
  case "clean":
    try FileManager.default.removeItem(at: files)
    return "removed \(files.path)"
  default: throw Failure(description: "unknown command \(name)")
  }
}

// A command's progress line: to stdout, and to the screen when the screen started the command.
var screenLog: ((String) -> Void)?
func say(_ line: String) {
  print(line)
  screenLog?(line)
}

@main
struct PipetteApp: App {
  init() {
    // devicectl device process launch --console ... ai.liquid.liquid-pipette status | run [flags] | bench [flags] |
    // clean: one command, then exit. Single App Mode relaunches the app with no arguments, to the screen.
    let args = CommandLine.arguments
    if let i = args.firstIndex(where: commands.contains) {
      setvbuf(stdout, nil, _IOLBF, 0)
      Thread {
        do {
          print(try command(args[i], Array(args[(i + 1)...])))
          exit(0)
        } catch {
          print("lfm: \(error)")
          exit(1)
        }
      }.start()
    }
  }

  var body: some Scene {
    WindowGroup { if CommandLine.arguments.contains("demo") { DemoScreen() } else { ContentView() } }
  }
}

struct ContentView: View {
  @State private var log = ""
  @State private var busy = CommandLine.arguments.contains(where: commands.contains)  // a headless command owns the app
  @State private var confirmClean = false

  var body: some View {
    VStack(spacing: 12) {
      HStack(spacing: 12) {
        Button("Status") { start("status") }
        Button("Plain") { start("run") }
        Button("DFlash2") { start("run", ["--draft"]) }
        Button("Bench") { start("bench") }
        Button("Clean", role: .destructive) { confirmClean = true }
      }
      .buttonStyle(.bordered)
      .disabled(busy)
      .confirmationDialog("Delete Documents/lfm3, bench.jsonl included?", isPresented: $confirmClean) {
        Button("Delete the model files and results", role: .destructive) { start("clean") }
      }
      ScrollView {
        Text(log).font(.system(.footnote, design: .monospaced)).frame(maxWidth: .infinity, alignment: .leading)
      }
    }
    .padding()
    .onAppear { if CommandLine.arguments.firstIndex(where: commands.contains) == nil { start("status") } }
  }

  private func start(_ name: String, _ args: [String] = []) {
    busy = true
    log = ([name] + args).joined(separator: " ") + "\n"
    screenLog = { line in DispatchQueue.main.async { log += line + "\n" } }
    Thread {
      let out: String
      do { out = try command(name, args) } catch { out = "lfm: \(error)" }
      print(out)
      DispatchQueue.main.async {
        screenLog = nil
        log += out
        busy = false
      }
    }.start()
  }
}
