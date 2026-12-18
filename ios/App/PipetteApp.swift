import Metal
import SwiftUI
import UIKit
import os

// The Mac makes these files and devicectl copies them in (ios/README.md): model.bin, draft.bin, prompt.txt.
let files = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("lfm3")

struct Failure: Error, CustomStringConvertible { let description: String }

// The CLI's flags; the model and the drafter are the files above.
struct Options {
  var draft = false, warmup = false, skipThermal = false
  var maxWait = 300  // readiness, seconds
  var n: Int32 = 128, ctx: Int32 = 4096, nodes: Int32 = 15, topK: Int32 = 50
  var eos: Int32 = 124900  // <|im_end|>
  var temp: Float = 0, penalty: Float = 1
  var seed: UInt32 = 0

  init(_ args: [String]) throws {
    var it = args.makeIterator()
    func value<T: LosslessStringConvertible>(_ flag: String) throws -> T {
      guard let s = it.next(), let v = T(s) else { throw Failure(description: "\(flag) needs a value") }
      return v
    }
    while let a = it.next() {
      switch a {
      case "--draft": draft = true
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

func memory() -> String {
  var info = task_vm_info_data_t()
  var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
  let kr = withUnsafeMutablePointer(to: &info) {
    $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
  }
  guard kr == KERN_SUCCESS else { return "memory: task_info failed (\(kr))" }
  return "memory: footprint \(info.phys_footprint >> 20) MiB, peak \(info.ledger_phys_footprint_peak >> 20) MiB, "
    + "available \(os_proc_available_memory() >> 20) MiB"
}

func gpuLine() -> String {
  let gpu = MTLCreateSystemDefaultDevice()
  return "gpu: \(gpu?.name ?? "none"), Apple10 \(gpu?.supportsFamily(.apple10) ?? false), Apple11 \(gpu?.supportsFamily(.apple11) ?? false)"
}

// Loads the model, decodes prompt.txt once and returns the CLI's timing lines; prints each token id as the CLI does.
func bench(_ o: Options) throws -> String {
  let prompt: [Int32] = try String(contentsOf: files.appendingPathComponent("prompt.txt"), encoding: .utf8)
    .split(separator: ",").map {
      guard let t = Int32($0.trimmingCharacters(in: .whitespacesAndNewlines)) else { throw Failure(description: "prompt.txt: \($0)") }
      return t
    }
  let P = Int32(prompt.count), errLen = 1024
  var err = [CChar](repeating: 0, count: errLen)
  let draft = o.draft ? files.appendingPathComponent("draft.bin").path : nil
  let power = try waitForExternalPower(maxWait: .seconds(o.maxWait))
  say(power)
  let gate = { try waitUntilReady(maxWait: .seconds(o.maxWait), skipThermal: o.skipThermal) }
  let beforeLoad = try gate()
  say(beforeLoad)
  let ctx = max(Int(o.ctx), Int(P) + Int(o.n) + 64)
  guard ctx <= Int(Int32.max) - 64 else { throw Failure(description: "-n and --ctx: at most \(Int32.max - 64) positions") }
  guard let e = lfm_open(files.appendingPathComponent("model.bin").path, draft, Int32(ctx), P, &err, errLen) else {
    throw Failure(description: String(cString: err))
  }
  defer { lfm_close(e) }
  let loaded = memory()
  let beforeRun = try gate()
  say(beforeRun)
  var s = lfm_stats()
  guard lfm_generate(e, prompt, P, o.n, o.eos, o.nodes, o.temp, o.topK, o.seed, o.penalty, o.warmup ? 1 : 0,
                     { t, _ in print(t) }, nil, &s, &err, errLen) == 0 else {
    throw Failure(description: String(cString: err))
  }
  var out = [gpuLine(),
             power,
             beforeLoad.replacingOccurrences(of: "readiness:", with: "readiness before load:"),
             loaded.replacingOccurrences(of: "memory:", with: "memory after load:"),
             beforeRun.replacingOccurrences(of: "readiness:", with: "readiness before run:"),
             String(format: "prefill: %d tokens in %.1f ms (%.0f tok/s)", s.prompt_tokens, s.prefill_ms, Double(s.prompt_tokens) / s.prefill_ms * 1e3)]
  if s.tokens > 1 {
    out.append(String(format: "decode:  %d tokens in %.1f ms (%.1f tok/s)", s.tokens - 1, s.decode_ms, Double(s.tokens - 1) / s.decode_ms * 1e3))
  }
  if o.draft {
    let c = Double(max(s.cycles, 1))
    out.append(String(format: "speculative: %d cycles, %.2f tokens per verify; per cycle %.3f ms wall, %.3f ms GPU",
                      s.cycles, Double(s.accepted) / c, s.decode_ms / c, s.gpu_ms / c))
  }
  out.append(memory())
  return out.joined(separator: "\n")
}

// What a run needs, read without running: the files, the charger, the readiness gate's criteria once, memory.
func status() -> String {
  let sizes = ["model.bin", "draft.bin", "prompt.txt"].map { name in
    let attrs = try? FileManager.default.attributesOfItem(atPath: files.appendingPathComponent(name).path)
    return "\(name) " + ((attrs?[.size] as? Int64).map { ByteCountFormatter.string(fromByteCount: $0, countStyle: .binary) } ?? "missing")
  }
  return ["files: " + sizes.joined(separator: ", "), gpuLine(), "power: " + powerWord(batteryState()),
          "readiness now: " + summary(ProcessInfo.processInfo.thermalState, dieC(), busyCores(), false), memory()]
    .joined(separator: "\n")
}

let commands = ["status", "run", "clean"]

// The same commands from devicectl and from the screen, off the main thread: status and run wait.
func command(_ name: String, _ args: [String]) throws -> String {
  DispatchQueue.main.sync { UIApplication.shared.isIdleTimerDisabled = true }  // a lock would suspend a wait or a run
  defer { DispatchQueue.main.sync { UIApplication.shared.isIdleTimerDisabled = false } }
  switch name {
  case "status": return status()
  case "run": return try bench(Options(args))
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
    // devicectl device process launch --console ... ai.liquid.liquid-pipette status | run [flags] | clean: one
    // command, then exit. Single App Mode relaunches the app with no arguments, to the screen.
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

  var body: some Scene { WindowGroup { ContentView() } }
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
        Button("Clean", role: .destructive) { confirmClean = true }
      }
      .buttonStyle(.bordered)
      .disabled(busy)
      .confirmationDialog("Delete Documents/lfm3?", isPresented: $confirmClean) {
        Button("Delete the model files", role: .destructive) { start("clean") }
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
