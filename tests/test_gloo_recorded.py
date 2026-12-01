"""One real Day 83 report from the development host, verified on any host.

``RECORDED_REPORT_JSON`` is the canonical file that ``gloo_cli run`` wrote
on 2026-11-27 at 10:29 IST under the shared timing lock, with torch 2.15.0
on macOS 27.2.1 (arm64). The ``uptime`` command printed load averages of
6.82, 6.55 and 6.04 before the run, from other jobs. The run is short: 2
and 4 ranks, six sizes from 1 KiB to 1 MiB, two warmup and five timed
iterations, so it describes that moment only. Up to 1 MiB the 4-rank times
do not grow with the size, so that fit has a negative slope and no ring
link. The report is here to be verified, by a host without torch too: the
verifier rebuilds every expected-sum digest with NumPy.
"""

import copy
import json
from pathlib import Path

import pytest

from ai_journey.gloo_cli import EXIT_OK, EXIT_REJECTED, main
from ai_journey.gloo_config import parse_config
from ai_journey.gloo_verify import GlooVerificationError, verify_report
from ai_journey.memory_access_plan import canonical_json_bytes
from ai_journey.memory_access_report import DIGEST_FIELD, seal_report

ROOT = Path(__file__).resolve().parents[1]
RECORDED_SHA256 = "d99045bde6c0187a3ac039c6392a85b690dce5c2c537a62e111e56c2a8ab8007"


def recorded_config():
    """The pinned config with the changes of the recorded run, and no others."""

    data = json.loads((ROOT / "config/day-83-gloo-allreduce.json").read_text())
    data["name"] = "day-83-gloo-allreduce-recorded"
    data["launch"]["world_sizes"] = [2, 4]
    data["launch"]["world_timeout_seconds"] = 60
    data["benchmark"].update(
        min_bytes=1024,
        max_bytes=1048576,
        warmup=2,
        iterations=5,
        max_runtime_seconds=120,
    )
    return parse_config(data)


# The canonical report of that run, byte for byte, without its final newline.
RECORDED_REPORT_JSON = (
    '{"backend":"gloo","config":{"benchmark":{"dtype":"float32","input_period":25'
    '1,"iterations":5,"max_bytes":1048576,"max_runtime_seconds":120,"min_bytes":1'
    '024,"op":"sum","step_factor":4,"warmup":2},"declared":{"algorithm":{"source"'
    ':"gloo-allreduce-cc","states":"case detail::AllreduceOptionsImpl::UNSPECIFIE'
    "D: case detail::AllreduceOptionsImpl::RING: ring(opts, reduceInputs, broadca"
    'stOutputs);","status":"declared","value":"ring"},"bus_factor":{"source":"ncc'
    'l-tests-performance","states":"B = S/t * (2*(n-1)/n) = algbw * (2*(n-1)/n)",'
    '"status":"declared","value":"2(n-1)/n"},"interface_variable":{"source":"pyto'
    'rch-distributed","states":"GLOO_SOCKET_IFNAME, for example export GLOO_SOCKE'
    'T_IFNAME=eth0","status":"declared","value":"GLOO_SOCKET_IFNAME"},"max_segmen'
    't_bytes":{"source":"gloo-allreduce-h","states":"static constexpr size_t kMax'
    'SegmentSize = 1024 * 1024;","status":"declared","value":1048576},"time_model'
    '":{"source":"nccl-tests-performance","states":"On large sizes, the time beco'
    "mes linear with the size (since it is roughly equal to overhead + size / bw)"
    '","status":"declared","value":"a + b*S"}},"launch":{"address":"127.0.0.1","c'
    'ollective_timeout_seconds":60,"shutdown_grace_seconds":5,"threads_per_rank":'
    '1,"world_sizes":[2,4],"world_timeout_seconds":60},"name":"day-83-gloo-allred'
    'uce-recorded","ring_check":{"reference_world_size":2,"tolerance":0.25},"sche'
    'ma_version":1,"sources":{"gloo-allreduce-cc":{"read_on":"2026-11-27","title"'
    ':"gloo allreduce.cc at 74cc005, the gloo commit that PyTorch v2.15.0 pins","'
    'url":"https://github.com/pytorch/gloo/blob/74cc005ae13f69c11d8a41e50b42025b6'
    '730e796/gloo/allreduce.cc"},"gloo-allreduce-h":{"read_on":"2026-11-27","titl'
    'e":"gloo allreduce.h at 74cc005, the gloo commit that PyTorch v2.15.0 pins",'
    '"url":"https://github.com/pytorch/gloo/blob/74cc005ae13f69c11d8a41e50b42025b'
    '6730e796/gloo/allreduce.h"},"nccl-tests-performance":{"read_on":"2026-11-27"'
    ',"title":"NCCL tests: Performance reported by NCCL tests (doc/PERFORMANCE.md'
    ')","url":"https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.m'
    'd"},"pytorch-distributed":{"read_on":"2026-11-27","title":"PyTorch 2.15 torc'
    'h.distributed: Choosing the network interface to use","url":"https://docs.py'
    'torch.org/docs/2.15/distributed.html"}},"statement":"A float32 sum all-reduc'
    "e through torch.distributed and the gloo backend, between local processes on"
    " one CPU over the loopback interface. The sweep follows nccl-tests all_reduc"
    'e_perf. The lab does not run NCCL, a GPU, NVLink, NVSwitch or InfiniBand."},'
    '"config_sha256":"db81e69529e4b0eb04bf54431726544637a00c600ccbb01fef1b5e81ecd'
    '11b93","environment":{"cpu_count":11,"numpy_version":"1.26.4","platform_mach'
    'ine":"arm64","platform_system":"Darwin","python_implementation":"CPython","p'
    'ython_version":"3.11.14","torch_version":"2.15.0"},"evidence_boundary":{"cpu'
    '_gloo_loopback_this_host":true,"cuda_used":false,"gpu_used":false,"host_spec'
    'ific":true,"infiniband_measured":false,"multi_gpu_claim":false,"multi_node_c'
    'laim":false,"nccl_used":false,"nvlink_measured":false,"nvswitch_measured":fa'
    'lse,"portable_performance_claim":false,"production_claim":false,"statement":'
    '"These are wall-clock times of torch.distributed all-reduces with the gloo b'
    "ackend between local processes on the CPU of the host that made this report,"
    " over its loopback interface, at the recorded load averages. All ranks share"
    " one CPU and one memory system. No NCCL, GPU, CUDA, NVLink, NVSwitch or Infi"
    "niBand was used, and no number here measures or predicts a GPU interconnect,"
    ' a network of hosts or production training.","vendor_result_claim":false},"f'
    'it":{"can_say":["how the median time of this host grows with the message siz'
    'e in each world, at the recorded load averages","the size at which the fitte'
    'd fixed part a equals the size part b * S on this host","where one straight '
    'line fails over the sweep: the residuals show it","whether one alpha and one'
    ' B of the ring formula describe every world size on this host"],"cannot_say"'
    ':["the latency or bandwidth of any link: all ranks share one CPU, one memory'
    " system and the loopback interface, so b mixes copies, float32 additions, so"
    'cket work and scheduling","how NCCL, a GPU, NVLink, NVSwitch or InfiniBand w'
    'ould perform: none of them ran","which part of a is gloo, Python, the barrie'
    'r skew or the operating system","the time of a size outside the sweep, or of'
    ' a run at another load","why the line fails where it fails: the residuals sh'
    'ow where, not why"],"method":"weighted least squares of median_ns = a + b * '
    "bytes over the sizes of one world, with weight 1 / median_ns**2 (relative re"
    'siduals); every sum is math.fsum (ai_journey.gpu_timing_fit.fit_line)","resi'
    'dual_rule":"residual = (median_ns - (a + b * bytes)) / median_ns"},"host_loa'
    'd":{"after":[6.830078125,6.56103515625,6.04833984375],"before":[6.8154296875'
    ',6.5537109375,6.04296875],"source":"os.getloadavg(): the 1, 5 and 15 minute '
    "load averages that uptime prints, read before and after each world and befor"
    'e and after the run"},"kind":"gloo_allreduce_cpu","label":"host-specific CPU'
    ' gloo loopback measurement","measured":true,"measurement_scope":"cpu_gloo_lo'
    'opback_this_host","method":{"check":"after the clock stops, every warmup and'
    " timed result is compared with the exact expected sum by torch.equal; the SH"
    "A-256 of the last result of each size must equal the digest of the exact sum"
    '","input":"rank r holds float32 (r + 1) * (1 + i mod P) at element i, so the'
    " sum over n ranks is n(n+1)/2 * (1 + i mod P); every partial sum is an integ"
    'er below 2^24, so each order of the float32 additions gives the exact sum","'
    'maximum":"iteration_max_ns[k] = the largest samples_ns[k] over the ranks: th'
    'e slowest rank ends the collective for the group","rates":"algbw_gb_per_seco'
    "nd = bytes / median_ns and busbw_gb_per_second = 2 (n - 1) bytes / (n median"
    "_ns), each one division of exact integers; the ranges use p75_ns (slower) an"
    'd p25_ns (faster) in place of median_ns","segments":"gloo_ring_model: the se'
    "gments and segment bytes that gloo allreduce.cc at the pinned commit picks f"
    'or the size; a model of the source, not an observation of the run","timing":'
    '"each iteration copies the rank input into the work tensor, runs dist.barrie'
    "r(), then times dist.all_reduce alone with time.perf_counter_ns; the warmup "
    'iterations are not timed"},"percentile_method":"nearest rank: sorted samples'
    "[ceil(p * n / 100) - 1] for p in 25, 50 and 75; median is p50 and IQR is p75"
    ' - p25; no interpolation","report_sha256":"d99045bde6c0187a3ac039c6392a85b69'
    '0dce5c2c537a62e111e56c2a8ab8007","ring":{"formula":"t = 2 (n - 1) alpha + 2 '
    "(n - 1) S / (n B); alpha = a / (2 (n - 1)) and B = 2 (n - 1) / (n b) from th"
    'e fit of each world","prediction_rule":"predicted_ns = 2 (n - 1) alpha_ref +'
    " 2 (n - 1) bytes / (n B_ref) with the alpha and B of the reference world; er"
    "ror = (predicted_ns - median_ns) / median_ns; a world agrees when every |err"
    'or| <= tolerance","reference_world_size":2,"tolerance":0.25,"worlds":[{"agre'
    'es":true,"alpha_ratio":1.0,"errors":[0.004030143872968982,0.1305408884235031'
    ",-0.09695530674944271,-0.03131642243188789,-0.06366124066238406,0.0252342035"
    '2612544],"link_ratio":1.0,"max_abs_error":0.1305408884235031,"predicted_ns":'
    "[448341.6285053233,449248.68553728954,452876.9136651545,467389.8261766141,52"
    '5441.4762224526,757648.0764058067],"reference":true,"ring_alpha_ns":224019.6'
    '380806673,"ring_link_gb_per_second":3.3867771173559262,"world_size":2},{"agr'
    'ees":false,"alpha_ratio":0.9917059034356328,"errors":[-0.1184583792820934,-0'
    ".14915404659158502,0.07800942158575354,0.03285897008250968,0.316403992405391"
    '97,0.30493458760568787],"link_ratio":null,"max_abs_error":0.3164039924053919'
    '7,"predicted_ns":[1344571.356999987,1345931.9425479365,1351374.2847397337,13'
    '73143.6535069232,1460221.128575681,1808531.028850712],"reference":false,"rin'
    'g_alpha_ns":222161.59757011165,"ring_link_gb_per_second":null,"world_size":4'
    '}]},"run":{"elapsed_ns":3181679416,"max_runtime_ns":120000000000},"runner":"'
    'subprocess_gloo_world","schema_version":1,"summary":{"checked_results":252,"'
    'label":"host-specific CPU gloo loopback measurement","load_average_after":[6'
    '.830078125,6.56103515625,6.04833984375],"load_average_before":[6.8154296875,'
    '6.5537109375,6.04296875],"mismatched_results":0,"sizes":6,"timed_samples":18'
    '0,"world_sizes":[2,4],"worlds":[{"intercept_ns":448039.2761613346,"largest_b'
    'usbw_gb_per_second":1.4189120433017592,"largest_median_ns":739000,"load_aver'
    'age_after":[6.8154296875,6.5537109375,6.04296875],"load_average_before":[6.8'
    '154296875,6.5537109375,6.04296875],"max_relative_residual":0.130540888423503'
    '1,"peak_busbw_bytes":1048576,"peak_busbw_gb_per_second":1.4189120433017592,"'
    'ring_agrees":true,"ring_alpha_ns":224019.6380806673,"ring_link_gb_per_second'
    '":3.3867771173559262,"ring_max_abs_error":0.1305408884235031,"slope_ns_per_b'
    'yte":0.29526596092650614,"smallest_median_ns":446542,"world_size":2},{"inter'
    'cept_ns":1332969.58542067,"largest_busbw_gb_per_second":1.134890473239018,"l'
    'argest_median_ns":1385917,"load_average_after":[6.830078125,6.56103515625,6.'
    '04833984375],"load_average_before":[6.8154296875,6.5537109375,6.04296875],"m'
    'ax_relative_residual":0.19448420108510514,"peak_busbw_bytes":1048576,"peak_b'
    'usbw_gb_per_second":1.134890473239018,"ring_agrees":false,"ring_alpha_ns":22'
    '2161.59757011165,"ring_link_gb_per_second":null,"ring_max_abs_error":0.31640'
    '399240539197,"slope_ns_per_byte":-0.030471745937412427,"smallest_median_ns":'
    '1525250,"world_size":4}]},"timer":"time.perf_counter_ns","verification":{"ca'
    'nnot_recompute":["the samples_ns of each rank: checked for form, then used f'
    'or every statistic; the CPU that verifies cannot observe them again","each o'
    "utput_sha256: compared with the digest of the exact sum, which the verifier "
    'rebuilds; a match cannot show that a rank computed it","checked_results and '
    'the mismatch counts: checked to be complete and zero","init_ns, the log byte'
    " counts, the gloo settings, the environment, the load averages and the elaps"
    'ed times: checked for form and bounds only"],"recomputed":["the config throu'
    'gh its parser, and its digest","the sizes and elements of each world, and th'
    'e gloo ring segments","the digest of the exact expected sum of each size and'
    ' world","the maximum over the ranks of each iteration, the nearest-rank stat'
    'istics and each rank median, from the raw samples","each algbw and busbw and'
    ' their ranges","the fit of each world with its own closed form, each residua'
    'l and each derived ring quantity","the ring predictions, errors and agreemen'
    't of each world","the summary and the SHA-256 seal"]},"worlds":[{"elapsed_ns'
    '":1537873791,"fit":{"asymptotic_algbw_gb_per_second":3.3867771173559262,"cro'
    'ssover_bytes":1517409.1681799204,"intercept_ns":448039.2761613346,"max_relat'
    'ive_residual":0.1305408884235031,"points":6,"residuals":[-0.0040301438729689'
    "82,-0.1305408884235031,0.09695530674944271,0.03131642243188789,0.06366124066"
    '238406,-0.02523420352612544],"ring_alpha_ns":224019.6380806673,"ring_link_gb'
    '_per_second":3.3867771173559262,"slope_ns_per_byte":0.29526596092650614},"gl'
    'oo_settings":{"interface":"lo0","removed":["GLOO_DEVICE_TRANSPORT","TORCH_GL'
    'OO_LAZY_INIT"],"variables":{"GLOO_SOCKET_IFNAME":"lo0","MKL_NUM_THREADS":"1"'
    ',"OMP_NUM_THREADS":"1"}},"host_load":{"after":[6.8154296875,6.5537109375,6.0'
    '4296875],"before":[6.8154296875,6.5537109375,6.04296875]},"ranks":[{"init_ns'
    '":12705042,"log_bytes":0,"rank":0,"torch_threads":1},{"init_ns":12727583,"lo'
    'g_bytes":0,"rank":1,"torch_threads":1}],"sizes":[{"algbw_gb_per_second":0.00'
    '22931773494990395,"algbw_range_gb_per_second":[0.002258406720524374,0.002349'
    '9713138267356],"busbw_gb_per_second":0.0022931773494990395,"busbw_range_gb_p'
    'er_second":[0.002258406720524374,0.0023499713138267356],"bytes":1024,"correc'
    'tness":{"checked_results":14,"expected_sha256":"c781e5994e4e1a545ae70ef30d15'
    '2bfb5f4c70c23445dacfb082890d285c35dd","mismatched_elements":0,"mismatched_re'
    'sults":0,"output_sha256":["c781e5994e4e1a545ae70ef30d152bfb5f4c70c23445dacfb'
    '082890d285c35dd","c781e5994e4e1a545ae70ef30d152bfb5f4c70c23445dacfb082890d28'
    '5c35dd"]},"elements":256,"gloo_ring_model":{"segment_bytes":256,"segments":4'
    '},"iteration_max_ns":[511958,435750,453417,446542,410875],"rank_median_ns":['
    '446542,439917],"rank_samples_ns":[[511958,417250,453417,446542,408417],[4989'
    '17,435750,439917,444250,410875]],"timing":{"count":5,"iqr_ns":17667,"max_ns"'
    ':511958,"median_ns":446542,"min_ns":410875,"p25_ns":435750,"p75_ns":453417}}'
    ',{"algbw_gb_per_second":0.010307643913180245,"algbw_range_gb_per_second":[0.'
    '010046405760985803,0.010322788765902539],"busbw_gb_per_second":0.01030764391'
    '3180245,"busbw_range_gb_per_second":[0.010046405760985803,0.0103227887659025'
    '39],"bytes":4096,"correctness":{"checked_results":14,"expected_sha256":"1099'
    'dd11056c7a03622dad8a539a979ff3171067615597c8c01f594a31967912","mismatched_el'
    'ements":0,"mismatched_results":0,"output_sha256":["1099dd11056c7a03622dad8a5'
    '39a979ff3171067615597c8c01f594a31967912","1099dd11056c7a03622dad8a539a979ff3'
    '171067615597c8c01f594a31967912"]},"elements":1024,"gloo_ring_model":{"segmen'
    't_bytes":1024,"segments":4},"iteration_max_ns":[413166,384208,407708,397375,'
    '396792],"rank_median_ns":[396792,397375],"rank_samples_ns":[[413166,364375,4'
    '07708,393833,396792],[406208,384208,403916,397375,392583]],"timing":{"count"'
    ':5,"iqr_ns":10916,"max_ns":413166,"median_ns":397375,"min_ns":384208,"p25_ns'
    '":396792,"p75_ns":407708}},{"algbw_gb_per_second":0.03266999002991027,"algbw'
    '_range_gb_per_second":[0.0262284164657593,0.03765718265250539],"busbw_gb_per'
    '_second":0.03266999002991027,"busbw_range_gb_per_second":[0.0262284164657593'
    ',0.03765718265250539],"bytes":16384,"correctness":{"checked_results":14,"exp'
    'ected_sha256":"3711a2d4451ab8cc1d6f69810a0d31229ce6dbff6a95a56bf67d0ead2763c'
    '0c4","mismatched_elements":0,"mismatched_results":0,"output_sha256":["3711a2'
    'd4451ab8cc1d6f69810a0d31229ce6dbff6a95a56bf67d0ead2763c0c4","3711a2d4451ab8c'
    'c1d6f69810a0d31229ce6dbff6a95a56bf67d0ead2763c0c4"]},"elements":4096,"gloo_r'
    'ing_model":{"segment_bytes":4096,"segments":4},"iteration_max_ns":[435083,42'
    '2458,629625,624666,501500],"rank_median_ns":[495833,501500],"rank_samples_ns'
    '":[[435083,422458,624916,624666,495833],[431792,419666,629625,588375,501500]'
    '],"timing":{"count":5,"iqr_ns":189583,"max_ns":629625,"median_ns":501500,"mi'
    'n_ns":422458,"p25_ns":435083,"p75_ns":624666}},{"algbw_gb_per_second":0.1358'
    '259067357513,"algbw_range_gb_per_second":[0.12661930550269232,0.139117735091'
    '26843],"busbw_gb_per_second":0.1358259067357513,"busbw_range_gb_per_second":'
    '[0.12661930550269232,0.13911773509126843],"bytes":65536,"correctness":{"chec'
    'ked_results":14,"expected_sha256":"83175be22db35ff0ff0050fee8195ae1b9a0ca66f'
    '882ab5b68b398d55e83ffcd","mismatched_elements":0,"mismatched_results":0,"out'
    'put_sha256":["83175be22db35ff0ff0050fee8195ae1b9a0ca66f882ab5b68b398d55e83ff'
    'cd","83175be22db35ff0ff0050fee8195ae1b9a0ca66f882ab5b68b398d55e83ffcd"]},"el'
    'ements":16384,"gloo_ring_model":{"segment_bytes":16384,"segments":4},"iterat'
    'ion_max_ns":[551875,517583,471083,453750,482500],"rank_median_ns":[479625,48'
    '2500],"rank_samples_ns":[[539208,501542,471083,449167,479625],[551875,517583'
    ',463834,453750,482500]],"timing":{"count":5,"iqr_ns":46500,"max_ns":551875,"'
    'median_ns":482500,"min_ns":453750,"p25_ns":471083,"p75_ns":517583}},{"algbw_'
    'gb_per_second":0.46714163010588666,"algbw_range_gb_per_second":[0.4418472553'
    '940646,0.46884685893136596],"busbw_gb_per_second":0.46714163010588666,"busbw'
    '_range_gb_per_second":[0.4418472553940646,0.46884685893136596],"bytes":26214'
    '4,"correctness":{"checked_results":14,"expected_sha256":"b5508f0c47fec89f10c'
    'd4cc580a45187a7e5076904e84e304602f2da1a65e69b","mismatched_elements":0,"mism'
    'atched_results":0,"output_sha256":["b5508f0c47fec89f10cd4cc580a45187a7e50769'
    '04e84e304602f2da1a65e69b","b5508f0c47fec89f10cd4cc580a45187a7e5076904e84e304'
    '602f2da1a65e69b"]},"elements":65536,"gloo_ring_model":{"segment_bytes":65536'
    ',"segments":4},"iteration_max_ns":[683042,528583,593291,559125,561166],"rank'
    '_median_ns":[554834,561166],"rank_samples_ns":[[683042,528583,554834,556125,'
    '545667],[665458,505792,593291,559125,561166]],"timing":{"count":5,"iqr_ns":3'
    '4166,"max_ns":683042,"median_ns":561166,"min_ns":528583,"p25_ns":559125,"p75'
    '_ns":593291}},{"algbw_gb_per_second":1.4189120433017592,"algbw_range_gb_per_'
    'second":[1.4139698455870753,1.4483934150876157],"busbw_gb_per_second":1.4189'
    '120433017592,"busbw_range_gb_per_second":[1.4139698455870753,1.4483934150876'
    '157],"bytes":1048576,"correctness":{"checked_results":14,"expected_sha256":"'
    '4ddb1db7ad3968c75cc62208ecface84282506a8019acf95f50064c4bc025c82","mismatche'
    'd_elements":0,"mismatched_results":0,"output_sha256":["4ddb1db7ad3968c75cc62'
    '208ecface84282506a8019acf95f50064c4bc025c82","4ddb1db7ad3968c75cc62208ecface'
    '84282506a8019acf95f50064c4bc025c82"]},"elements":262144,"gloo_ring_model":{"'
    'segment_bytes":262144,"segments":4},"iteration_max_ns":[723958,739000,801167'
    ',741583,703500],"rank_median_ns":[736541,729125],"rank_samples_ns":[[723958,'
    '736541,778958,741583,703500],[720333,739000,801167,729125,698416]],"timing":'
    '{"count":5,"iqr_ns":17625,"max_ns":801167,"median_ns":739000,"min_ns":703500'
    ',"p25_ns":723958,"p75_ns":741583}}],"world_size":2},{"elapsed_ns":1577743125'
    ',"fit":{"asymptotic_algbw_gb_per_second":null,"crossover_bytes":null,"interc'
    'ept_ns":1332969.58542067,"max_relative_residual":0.19448420108510514,"points'
    '":6,"residuals":[0.12608530906223234,0.15742724731770186,-0.0629294879838282'
    ',-0.0011385000055780367,-0.19448420108510514,0.06125861508834813],"ring_alph'
    'a_ns":222161.59757011165,"ring_link_gb_per_second":null,"slope_ns_per_byte":'
    '-0.030471745937412427},"gloo_settings":{"interface":"lo0","removed":["GLOO_D'
    'EVICE_TRANSPORT","TORCH_GLOO_LAZY_INIT"],"variables":{"GLOO_SOCKET_IFNAME":"'
    'lo0","MKL_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}},"host_load":{"after":[6.8'
    '30078125,6.56103515625,6.04833984375],"before":[6.8154296875,6.5537109375,6.'
    '04296875]},"ranks":[{"init_ns":20872292,"log_bytes":0,"rank":0,"torch_thread'
    's":1},{"init_ns":21801875,"log_bytes":0,"rank":1,"torch_threads":1},{"init_n'
    's":21668000,"log_bytes":0,"rank":2,"torch_threads":1},{"init_ns":22108333,"l'
    'og_bytes":0,"rank":3,"torch_threads":1}],"sizes":[{"algbw_gb_per_second":0.0'
    '006713653499426323,"algbw_range_gb_per_second":[0.0006708885473297457,0.0006'
    '757216000612372],"busbw_gb_per_second":0.0010070480249139485,"busbw_range_gb'
    '_per_second":[0.0010063328209946184,0.001013582400091856],"bytes":1024,"corr'
    'ectness":{"checked_results":28,"expected_sha256":"6d98b0aaeddc3be5c0c87c37c1'
    '35783a0e343a7a3de27a8b9c5e7fb56781f011","mismatched_elements":0,"mismatched_'
    'results":0,"output_sha256":["6d98b0aaeddc3be5c0c87c37c135783a0e343a7a3de27a8'
    'b9c5e7fb56781f011","6d98b0aaeddc3be5c0c87c37c135783a0e343a7a3de27a8b9c5e7fb5'
    '6781f011","6d98b0aaeddc3be5c0c87c37c135783a0e343a7a3de27a8b9c5e7fb56781f011"'
    ',"6d98b0aaeddc3be5c0c87c37c135783a0e343a7a3de27a8b9c5e7fb56781f011"]},"eleme'
    'nts":256,"gloo_ring_model":{"segment_bytes":128,"segments":8},"iteration_max'
    '_ns":[1526334,1525250,1511125,1515417,1552292],"rank_median_ns":[1486417,146'
    '5000,1519209,1508708],"rank_samples_ns":[[1481958,1496000,1486417,1480417,15'
    "39917],[1526334,1465000,1448750,1439375,1494250],[1519209,1525250,1511125,14"
    '61125,1552292],[1508708,1520083,1474333,1515417,1492500]],"timing":{"count":'
    '5,"iqr_ns":10917,"max_ns":1552292,"median_ns":1525250,"min_ns":1511125,"p25_'
    'ns":1515417,"p75_ns":1526334}},{"algbw_gb_per_second":0.0025893322797313316,'
    '"algbw_range_gb_per_second":[0.002574076983503535,0.002676977211708638],"bus'
    'bw_gb_per_second":0.0038839984195969974,"busbw_range_gb_per_second":[0.00386'
    '11154752553026,0.004015465817562958],"bytes":4096,"correctness":{"checked_re'
    'sults":28,"expected_sha256":"cf588bbc7e17c5efedf1d7bd99552ef4958cedc02977da9'
    '95d8449a18abd5007","mismatched_elements":0,"mismatched_results":0,"output_sh'
    'a256":["cf588bbc7e17c5efedf1d7bd99552ef4958cedc02977da995d8449a18abd5007","c'
    'f588bbc7e17c5efedf1d7bd99552ef4958cedc02977da995d8449a18abd5007","cf588bbc7e'
    '17c5efedf1d7bd99552ef4958cedc02977da995d8449a18abd5007","cf588bbc7e17c5efedf'
    '1d7bd99552ef4958cedc02977da995d8449a18abd5007"]},"elements":1024,"gloo_ring_'
    'model":{"segment_bytes":512,"segments":8},"iteration_max_ns":[1591250,143029'
    '2,1592375,1581875,1530084],"rank_median_ns":[1530084,1567291,1521083,1520459'
    '],"rank_samples_ns":[[1591166,1430292,1533583,1503125,1530084],[1567291,1401'
    "000,1592375,1581875,1506292],[1591250,1368291,1548417,1521083,1487958],[1526"
    '375,1410291,1526584,1520459,1493083]],"timing":{"count":5,"iqr_ns":61166,"ma'
    'x_ns":1592375,"median_ns":1581875,"min_ns":1430292,"p25_ns":1530084,"p75_ns"'
    ':1591250}},{"algbw_gb_per_second":0.013069736906132263,"algbw_range_gb_per_s'
    'econd":[0.012865756075190544,0.013503300412994619],"busbw_gb_per_second":0.0'
    '19604605359198394,"busbw_range_gb_per_second":[0.019298634112785817,0.020254'
    '950619491927],"bytes":16384,"correctness":{"checked_results":28,"expected_sh'
    'a256":"8ad362d62105e06bb604b8d418bedfce1be182926622709ea4bd17410608f72e","mi'
    'smatched_elements":0,"mismatched_results":0,"output_sha256":["8ad362d62105e0'
    '6bb604b8d418bedfce1be182926622709ea4bd17410608f72e","8ad362d62105e06bb604b8d'
    '418bedfce1be182926622709ea4bd17410608f72e","8ad362d62105e06bb604b8d418bedfce'
    '1be182926622709ea4bd17410608f72e","8ad362d62105e06bb604b8d418bedfce1be182926'
    '622709ea4bd17410608f72e"]},"elements":4096,"gloo_ring_model":{"segment_bytes'
    '":2048,"segments":8},"iteration_max_ns":[1273458,1213333,1184875,1359417,125'
    '3583],"rank_median_ns":[1217792,1190417,1239916,1238500],"rank_samples_ns":['
    "[1217792,1213333,1119625,1319625,1253583],[1273458,1190417,1184875,1359417,1"
    "189959],[1239916,1200583,1141458,1299667,1240458],[1246917,1183625,1150541,1"
    '356000,1238500]],"timing":{"count":5,"iqr_ns":60125,"max_ns":1359417,"median'
    '_ns":1253583,"min_ns":1184875,"p25_ns":1213333,"p75_ns":1273458}},{"algbw_gb'
    '_per_second":0.04929523964259146,"algbw_range_gb_per_second":[0.048805771854'
    '46443,0.050275326763541184],"busbw_gb_per_second":0.07394285946388719,"busbw'
    '_range_gb_per_second":[0.07320865778169665,0.07541299014531178],"bytes":6553'
    '6,"correctness":{"checked_results":28,"expected_sha256":"1133e1df362e659c958'
    '9425681b7bcb637dc5d78c11068b3db85a55488f7585e","mismatched_elements":0,"mism'
    'atched_results":0,"output_sha256":["1133e1df362e659c9589425681b7bcb637dc5d78'
    'c11068b3db85a55488f7585e","1133e1df362e659c9589425681b7bcb637dc5d78c11068b3d'
    'b85a55488f7585e","1133e1df362e659c9589425681b7bcb637dc5d78c11068b3db85a55488'
    'f7585e","1133e1df362e659c9589425681b7bcb637dc5d78c11068b3db85a55488f7585e"]}'
    ',"elements":16384,"gloo_ring_model":{"segment_bytes":8192,"segments":8},"ite'
    'ration_max_ns":[1342792,1303542,1261541,1329459,1645708],"rank_median_ns":[1'
    '299541,1290417,1261709,1329459],"rank_samples_ns":[[1329417,1299541,1241458,'
    "1274834,1537833],[1290417,1267917,1223583,1328500,1576042],[1206584,1261709,"
    '1261541,1326291,1539250],[1342792,1303542,1225833,1329459,1645708]],"timing"'
    ':{"count":5,"iqr_ns":39250,"max_ns":1645708,"median_ns":1329459,"min_ns":126'
    '1541,"p25_ns":1303542,"p75_ns":1342792}},{"algbw_gb_per_second":0.2363254451'
    '2057696,"algbw_range_gb_per_second":[0.2300517770952172,0.24069229886376678]'
    ',"busbw_gb_per_second":0.35448816768086544,"busbw_range_gb_per_second":[0.34'
    '50776656428258,0.3610384482956502],"bytes":262144,"correctness":{"checked_re'
    'sults":28,"expected_sha256":"840fb18ab76e6f3d3540d76d38fb907a36b93233ba118fa'
    'deae40eda3feca7a0","mismatched_elements":0,"mismatched_results":0,"output_sh'
    'a256":["840fb18ab76e6f3d3540d76d38fb907a36b93233ba118fadeae40eda3feca7a0","8'
    '40fb18ab76e6f3d3540d76d38fb907a36b93233ba118fadeae40eda3feca7a0","840fb18ab7'
    '6e6f3d3540d76d38fb907a36b93233ba118fadeae40eda3feca7a0","840fb18ab76e6f3d354'
    '0d76d38fb907a36b93233ba118fadeae40eda3feca7a0"]},"elements":65536,"gloo_ring'
    '_model":{"segment_bytes":32768,"segments":8},"iteration_max_ns":[1109250,108'
    '9125,1139500,1055000,1154334],"rank_median_ns":[1089125,1104500,1074166,1081'
    '458],"rank_samples_ns":[[1109250,1089125,1139500,1029875,1054416],[1104500,1'
    "083292,1133375,1041083,1106500],[1056375,1074166,1131333,1022208,1117041],[1"
    '028792,1081458,1114750,1055000,1154334]],"timing":{"count":5,"iqr_ns":50375,'
    '"max_ns":1154334,"median_ns":1109250,"min_ns":1055000,"p25_ns":1089125,"p75_'
    'ns":1139500}},{"algbw_gb_per_second":0.756593648826012,"algbw_range_gb_per_s'
    'econd":[0.7490941511310252,0.7610095255375124],"busbw_gb_per_second":1.13489'
    '0473239018,"busbw_range_gb_per_second":[1.1236412266965379,1.141514288306268'
    '8],"bytes":1048576,"correctness":{"checked_results":28,"expected_sha256":"07'
    '840c26b9dfed421a56b1cb79b8c878e9334ebe914ff7b4606402b72dd81721","mismatched_'
    'elements":0,"mismatched_results":0,"output_sha256":["07840c26b9dfed421a56b1c'
    'b79b8c878e9334ebe914ff7b4606402b72dd81721","07840c26b9dfed421a56b1cb79b8c878'
    'e9334ebe914ff7b4606402b72dd81721","07840c26b9dfed421a56b1cb79b8c878e9334ebe9'
    '14ff7b4606402b72dd81721","07840c26b9dfed421a56b1cb79b8c878e9334ebe914ff7b460'
    '6402b72dd81721"]},"elements":262144,"gloo_ring_model":{"segment_bytes":13107'
    '2,"segments":8},"iteration_max_ns":[1399792,1469292,1385917,1310709,1377875]'
    ',"rank_median_ns":[1377583,1373000,1352041,1376083],"rank_samples_ns":[[1377'
    "583,1397916,1385917,1261209,1363084],[1371250,1402250,1376709,1299625,137300"
    "0],[1399792,1428208,1342666,1283917,1352041],[1376083,1469292,1357709,131070"
    '9,1377875]],"timing":{"count":5,"iqr_ns":21917,"max_ns":1469292,"median_ns":'
    '1385917,"min_ns":1310709,"p25_ns":1377875,"p75_ns":1399792}}],"world_size":4'
    "}]}"
)


def recorded():
    return json.loads(RECORDED_REPORT_JSON)


def test_the_recorded_report_is_canonical_and_verifies_against_its_config():
    report = recorded()
    summary = verify_report(report, config=recorded_config())

    assert canonical_json_bytes(report) == RECORDED_REPORT_JSON.encode("ascii")
    assert summary["report_sha256"] == report[DIGEST_FIELD] == RECORDED_SHA256
    assert summary["measured"] is True
    assert summary["scope"] == "cpu_gloo_loopback_this_host"
    assert summary["world_sizes"] == [2, 4]
    assert summary["timed_samples"] == (2 + 4) * 6 * 5
    assert summary["checked_results"] == (2 + 4) * 6 * 7
    assert report["evidence_boundary"]["nccl_used"] is False
    assert report["environment"]["torch_version"] == "2.15.0"


def test_the_recorded_numbers_that_the_guide_cites():
    report = recorded()
    two, four = report["worlds"]
    ring = {row["world_size"]: row for row in report["ring"]["worlds"]}

    assert report["host_load"]["before"] == [6.8154296875, 6.5537109375, 6.04296875]
    assert {world["gloo_settings"]["interface"] for world in report["worlds"]} == {
        "lo0"
    }
    assert [rank["log_bytes"] for rank in two["ranks"] + four["ranks"]] == [0] * 6
    assert two["fit"]["ring_link_gb_per_second"] == pytest.approx(3.387, abs=5e-4)
    assert two["fit"]["max_relative_residual"] == pytest.approx(0.131, abs=5e-4)
    assert ring[2]["agrees"] is True
    assert four["fit"]["slope_ns_per_byte"] < 0
    assert four["fit"]["ring_link_gb_per_second"] is None
    assert ring[4]["link_ratio"] is None and ring[4]["agrees"] is False


def test_the_cli_verifies_the_recorded_file(tmp_path, capsys):
    path = tmp_path / "recorded.json"
    path.write_text(RECORDED_REPORT_JSON + "\n", encoding="ascii")

    assert main(["verify", "--report", str(path)]) == EXIT_OK
    line = capsys.readouterr().out.strip()
    assert line.startswith(f"verified_gloo_allreduce_measurement={RECORDED_SHA256} ")
    assert "worlds=2,4 sizes=6 timed_samples=180 checked_results=252" in line


@pytest.mark.parametrize(
    "change",
    [
        lambda report: report["worlds"][1]["sizes"][5]["rank_samples_ns"][2].reverse(),
        lambda report: report["worlds"][0]["sizes"][0]["rank_samples_ns"][1].pop(),
        lambda report: report.update(measured=False),
        lambda report: report["worlds"][0]["fit"].update(intercept_ns=1.0),
    ],
)
def test_a_changed_recorded_report_is_rejected(tmp_path, change, capsys):
    report = copy.deepcopy(recorded())
    change(report)
    unsigned = {key: value for key, value in report.items() if key != DIGEST_FIELD}
    resealed = seal_report(unsigned)
    path = tmp_path / "changed.json"
    path.write_bytes(canonical_json_bytes(resealed) + b"\n")

    with pytest.raises(GlooVerificationError):
        verify_report(resealed)
    assert main(["verify", "--report", str(path)]) == EXIT_REJECTED
