import Darwin
import Foundation
import UIKit

// The readiness gate of internal-pipette-clients' iOS app (ios/Pipette/Pipette/Readiness/Ios.swift, Wait.swift) with
// its internal die sensor: wait until the thermal state is nominal, the SoC die is under 36 C and under one core is
// busy. Values are the clients app's.

let maxDieC = 36.0  // the measured idle floor is about 35 C; raise it in a warmer room
let maxBusyCores = 1.0
let pollInterval: Duration = .seconds(3)

/// The clients app's external power wait (Run/RunCell.swift, waitForExternalPower), ahead of the gate: polls until the
/// phone is charging or plugged in and full, or throws `device_not_ready` after `maxWait`.
func waitForExternalPower(maxWait: Duration) throws -> UIDevice.BatteryState {
  let started = ContinuousClock.now
  var reported = false
  while true {
    let state = batteryState()
    if state == .charging || state == .full { return state }
    let elapsed = ContinuousClock.now - started
    if elapsed >= maxWait { throw Failure(description: "device_not_ready after \(maxWait): external power could not be confirmed") }
    if !reported {
      say("power: waiting for external power, \(powerWord(state))")
      reported = true
    }
    Thread.sleep(forTimeInterval: min(pollInterval, maxWait - elapsed) / .seconds(1))
  }
}

/// Off the main thread only: UIDevice answers on the main one.
func batteryState() -> UIDevice.BatteryState {
  DispatchQueue.main.sync {
    UIDevice.current.isBatteryMonitoringEnabled = true
    return UIDevice.current.batteryState
  }
}

func powerWord(_ state: UIDevice.BatteryState) -> String {
  [.charging: "charging", .full: "plugged in, full", .unplugged: "on battery"][state] ?? "unknown"
}

/// The gate's criteria read once, and how long the gate waited for them.
struct Reading {
  let state: ProcessInfo.ThermalState
  let die: Double?
  let busy: Double?
  var waited: Double = 0  // seconds

  static func now() -> Reading { Reading(state: ProcessInfo.processInfo.thermalState, die: dieC(), busy: busyCores()) }

  /// e.g. `thermal=state:nominal die:42C(hot) cpu=busy:0.4cores(ok)`, as the clients app logs it.
  func summary(skipThermal: Bool = false) -> String {
    let dieField = die.map { String(format: "die:%.0fC(%@)", $0, $0 < maxDieC ? "ok" : "hot") } ?? "die:unreadable"
    let cpuField = busy.map { String(format: "cpu=busy:%.1fcores(%@)", $0, $0 < maxBusyCores ? "ok" : "busy") } ?? "cpu=busy:unreadable"
    return "thermal=state:\(thermalWord(state))\(skipThermal ? "[SKIPPED]" : "") \(dieField) \(cpuField)"
  }

  var record: [String: Any] {
    ["thermal_state": thermalWord(state), "die_c": die ?? NSNull(), "busy_cores": busy ?? NSNull(), "waited_s": waited]
  }
}

func thermalWord(_ state: ProcessInfo.ThermalState) -> String {
  [.nominal: "nominal", .fair: "fair", .serious: "serious", .critical: "critical"][state] ?? "unknown"
}

/// Polls until the device is ready, or throws `device_not_ready` after `maxWait`. `skipThermal` waives the thermal
/// state and die criteria; the CPU one always applies. An unreadable die sensor falls back to the thermal state.
func waitUntilReady(maxWait: Duration, skipThermal: Bool) throws -> Reading {
  let started = ContinuousClock.now
  while true {
    let polled = ContinuousClock.now
    var r = Reading.now()
    let thermalOk = skipThermal || (r.state == .nominal && r.die.map { $0 < maxDieC } ?? true)
    let cpuOk = r.busy.map { $0 < maxBusyCores } ?? false
    let elapsed = ContinuousClock.now - started
    if thermalOk && cpuOk {
      r.waited = elapsed / .seconds(1)
      return r
    }
    if elapsed >= maxWait { throw Failure(description: "device_not_ready after \(maxWait): \(r.summary(skipThermal: skipThermal))") }
    say("readiness: waiting, \(r.summary(skipThermal: skipThermal))")
    let rest = min(max(.zero, pollInterval - (ContinuousClock.now - polled)), maxWait - elapsed)
    Thread.sleep(forTimeInterval: rest / .seconds(1))
  }
}

func dieC() -> Double? {
  let celsius = pipette_soc_temp()
  return celsius > 0 ? celsius : nil
}

/// Busy cores over a 1 s window of HOST_CPU_LOAD_INFO, which refreshes about once a second; sampled again when the
/// window saw no refresh.
func busyCores() -> Double? {
  let cores = ProcessInfo.processInfo.activeProcessorCount
  guard cores > 0, let ratio = busyRatio() ?? busyRatio() else { return nil }  // unreadable fails the gate
  return ratio * Double(cores)
}

func busyRatio() -> Double? {
  guard let before = cpuTicks() else { return nil }
  Thread.sleep(forTimeInterval: 1)
  guard let after = cpuTicks() else { return nil }
  let deltas = zip(after, before).map { UInt64($0 &- $1) }  // 32-bit counters: a wrap reads as the small delta
  let total = deltas.reduce(0, +)
  guard total > 0 else { return nil }
  return min(max(1 - Double(deltas[Int(CPU_STATE_IDLE)]) / Double(total), 0), 1)
}

func cpuTicks() -> [UInt32]? {
  var info = host_cpu_load_info()
  var count = mach_msg_type_number_t(MemoryLayout<host_cpu_load_info>.size / MemoryLayout<integer_t>.size)
  let host = mach_host_self()
  defer { mach_port_deallocate(mach_task_self_, host) }  // a send right per call
  let status = withUnsafeMutablePointer(to: &info) {
    $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { host_statistics(host, HOST_CPU_LOAD_INFO, $0, &count) }
  }
  guard status == KERN_SUCCESS else { return nil }
  return [info.cpu_ticks.0, info.cpu_ticks.1, info.cpu_ticks.2, info.cpu_ticks.3]
}
