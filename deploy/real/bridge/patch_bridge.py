"""Patch a copy of fyj's SONIC handover bridge for the gen4 student.

usage: python3 patch_bridge.py <copied deploy root>   (the directory holding cpp/ and vendor/)

Changes, each validated in sim/handover.py:
  1. contract gains = ULTRA training gains, waist scaled by config.json (student targets use the same)
  2. ACTIVE effort projection 0.8 * limit = ULTRA's torque clip
  3. SONIC -> student blend 0.3 s (SONIC already tracked the student's start pose)
  4. after the blend go straight to ACTIVE (no stand/motion handshake)
  5. motion.complete -> no 1 s hold of the last student target (it falls in sim 3/4)
  6. student -> SONIC return blend 0.5 s
  7. raw 40-byte wireless_remote forwarded to <state_socket>.remote (SONIC ignores the remote in zmq mode)
  8. ACTIVE: student feed-forward torque. The conductor clips targets to the accepted range (10: the full range; the bridge latches
     DAMPING otherwise) and sends the clipped part as tau_ff = kp (q_des - q_clip). The motors get ULTRA's torque
     for the unclipped target, clip(PD(q_clip) + tau_ff, +-0.8 effort); tau_ff = 0 is the previous behaviour.
     The effort fault (-> DAMPING) checks the total torque. Every other stage, and the blend into the student, tau = 0.
  9. ACTIVE ankle-pitch torque cap = config ankle_pitch_effort_fraction x 50 Nm (training: 0.8 = 40 Nm). In the real
     carries of 2026-10-27 the student asks for > 40 Nm at the ankles 21-50% of the time (sim 7-10%). At most 0.98:
     the effort fault latches DAMPING at the full 50 Nm.
  2 follows the gain set: ultra 0.8 (the ULTRA students' training clip), sonic 0.98 (the SONIC-token student trains at the
     full limit; the effort fault latches DAMPING at 1.0). kEffortLimitNm stays fyj's (hip pitch 88 Nm): the 2026-10-29
     confirmation put down more boxes with 86 Nm hips (48/96) than with 136 Nm (41/96).
  10. accepted target range = the full joint range (fyj: the inner 90%; 2026-11-01, user's decision). The measured-state
     check is unchanged: q beyond a joint limit by more than 0.1 rad latches DAMPING (2026-11-01 17:40: left ankle roll).
     hrsi_deploy/contract.py SAFE_Q_* (the conductor's clip) is computed the same way, bit for bit.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from hrsi_deploy.contract import deploy_gains  # noqa: E402

# Gains = ULTRA training gains, waist rescaled per robot/config.json (sim: waist kd x2 is the best variant
# under the measured joint friction). The conductor sends exactly these; the bridge rejects anything else.
cfg = json.loads(''.join(l for l in open(REPO / 'robot/config.json') if not l.lstrip().startswith('//')))
GAIN_SET = sys.argv[2] if len(sys.argv) > 2 else cfg['gain_set']
KP, KD = deploy_gains(cfg['waist_kp_scale'], cfg['waist_kd_scale'], GAIN_SET)
ACTIVE = dict(ultra=0.8, sonic=0.98)[GAIN_SET]
ANKLE = max(cfg['ankle_pitch_effort_fraction'], ACTIVE)
assert ANKLE <= 0.98, 'the effort fault latches DAMPING at the full 50 Nm'
cpp_array = lambda v: ','.join(f'{x:.6f}f' for x in v) + '};'
ULTRA_KP, ULTRA_KD = cpp_array(KP), cpp_array(KD)


def replace(path, old, new, count=1):
    text = path.read_text()
    assert text.count(old) == count, f'{path.name}: expected {count}x {old[:60]!r}, found {text.count(old)}'
    path.write_text(text.replace(old, new))


def replace_block(path, start, end, new):
    text = path.read_text()
    i = text.index(start); j = text.index(end, i) + len(end)
    path.write_text(text[:i] + start + new + text[j:])


root = Path(sys.argv[1]) / 'cpp'
contract, safety = root / 'include/g1_contract.hpp', root / 'include/safety_transition.hpp'
relay, bridge = root / 'include/lowstate_relay.hpp', root / 'src/g1_active_bridge.cpp'
command = root / 'include/handover_command.hpp'

replace_block(contract, 'constexpr std::array<float, kContractJoints> kKp{\n  ', '};', ULTRA_KP)                 # 1
replace_block(contract, 'constexpr std::array<float, kContractJoints> kKd{\n  ', '};', ULTRA_KD)
replace(safety, 'constexpr float kActiveEffortFraction = 0.999f;', f'constexpr float kActiveEffortFraction = {ACTIVE:.3f}f;')  # 2
replace(bridge, '''          const double blend_seconds = sonic_prealigned_handover_
              ? our_g1::safety::kPrealignedPolicyBlendSeconds
              : our_g1::safety::kPolicyBlendSeconds;''', '          const double blend_seconds = 0.3;')    # 3
replace(bridge, '''            if (sonic_prealigned_handover_) {
              SetStage(Stage::Active,
                       "prealigned_crossfade_complete_motion_active");
            } else {
              SetStage(Stage::StandActive,
                       "utol_stationary_policy_active_auto_start_in_1s");
            }''', '            SetStage(Stage::Active, "student_blend_complete_active");')                              # 4
replace(bridge, 'if (command_safe && (now - stage_start_ns_) * 1e-9 >= 1.0) {',
        'if (command_safe && (now - stage_start_ns_) * 1e-9 >= 0.0) {')                                              # 5
replace(bridge, '''              now, stage_start_ns_) / our_g1::safety::kPolicyBlendSeconds;
          const auto command = our_g1::handover::Blend(
              sonic_blend_from_, FromSonic(latest_sonic), ratio);
          if (PublishFullCommand(state, command) && ratio >= 1.0)
            SetStage(Stage::SonicActive, "sonic_resumed_after_utol_motion");''', '''              now, stage_start_ns_) / 0.5;
          const auto command = our_g1::handover::Blend(
              sonic_blend_from_, FromSonic(latest_sonic), ratio);
          if (PublishFullCommand(state, command) && ratio >= 1.0)
            SetStage(Stage::SonicActive, "sonic_resumed_after_utol_motion");''')                                     # 6
replace(relay, '      : sender_(state_socket) {', '      : sender_(state_socket), remote_sender_(state_socket + ".remote") {')  # 7
replace(relay, '    const auto remote_bytes = state.wireless_remote().size();',
        '    const auto remote_bytes = state.wireless_remote().size();\n    remote_sender_.Send(remote, remote_bytes);')
replace(relay, '  DatagramSender sender_;', '  DatagramSender sender_;\n  DatagramSender remote_sender_;')
replace(bridge, '  std::array<float, our_g1::kJoints> command_q_{};',                                                  # 8
        '  std::array<float, our_g1::kJoints> command_q_{};\n  std::array<float, our_g1::kJoints> command_tau_{};')
replace(bridge, '      TraceCycle trace_cycle(this, state, now);',
        '      TraceCycle trace_cycle(this, state, now);\n      command_tau_.fill(0.f);')
replace(bridge, '  void HoldLastSafeTarget(const our_g1::StateFrameV1& state) {\n',
        '  void HoldLastSafeTarget(const our_g1::StateFrameV1& state) {\n    command_tau_.fill(0.f);\n')
replace(bridge, '''          EnterDamping("active_" + target_fault);
        } else {
          for (std::size_t i = 0; i < our_g1::kJoints; ++i) {
            command_q_[i] = our_g1::safety::ProjectEffortTarget(
                latest_target.payload.q_target[i],
                state.payload.q[i], state.payload.dq[i],
                our_g1::kKp[i], our_g1::kKd[i], our_g1::kEffortLimitNm[i],
                our_g1::safety::kActiveEffortFraction);
          }''', '''          EnterDamping("active_" + target_fault);
        } else {
          for (std::size_t i = 0; i < our_g1::kJoints; ++i) {
            const float q_t = latest_target.payload.q_target[i], q = state.payload.q[i], dq = state.payload.dq[i];
            const float fraction = (i == 4 || i == 10) ? ANKLE_PITCH : our_g1::safety::kActiveEffortFraction;   // 9
            command_q_[i] = our_g1::safety::ProjectEffortTarget(
                q_t, q, dq, our_g1::kKp[i], our_g1::kKd[i], our_g1::kEffortLimitNm[i], fraction);
            const float e = fraction * our_g1::kEffortLimitNm[i];
            const float wanted = std::clamp(our_g1::safety::PredictedPdEffort(our_g1::kKp[i], our_g1::kKd[i], q_t, q, dq)
                                            + latest_target.payload.tau_ff[i], -e, e);
            command_tau_[i] = wanted - our_g1::safety::PredictedPdEffort(our_g1::kKp[i], our_g1::kKd[i], command_q_[i], q, dq);
          }'''.replace('ANKLE_PITCH', f'{ANKLE:.3f}f'))
replace(bridge, 'motor.tau() = 0.f;', 'motor.tau() = damping ? 0.f : command_tau_[i];')
replace(bridge, 'requested[joint] = {target_q[joint], 0.f, 0.f,',
        'requested[joint] = {target_q[joint], 0.f, damping ? 0.f : command_tau_[joint],')
replace(bridge, '''          state.payload.dq[i]);
      if (!our_g1::safety::PredictedPdEffortWithinLimit(
              our_g1::kKp[i], our_g1::kKd[i], target_q[i], state.payload.q[i],
              state.payload.dq[i], our_g1::kEffortLimitNm[i])) {''', '''          state.payload.dq[i]) + command_tau_[i];
      if (!(std::isfinite(predicted) && std::abs(predicted) <= our_g1::kEffortLimitNm[i])) {''')
replace(command, 'target.payload.tau_ff[joint], target.payload.kp[joint],', '0.f, target.payload.kp[joint],')
replace(contract, 'constexpr float kSafePositionRangeFraction = 0.9f;', 'constexpr float kSafePositionRangeFraction = 1.0f;')  # 10
print('patched', root)
