"""One real Day 86 report from the development host, verified on any host.

``RECORDED_REPORT_JSON`` is the canonical file that ``metal_paged_cli run``
wrote in a fresh process on 2026-12-01 at 17:26 IST under the shared GPU
lock, with torch 2.15.0 on macOS 27.2.1 (arm64). The ``uptime`` command
printed load averages of 11.05, 13.74 and 13.86 before the run and 10.49,
13.58 and 13.80 after it, from other jobs. The run is short: two
correctness cases, two timing points of 1 x 128 and 8 x 64 tokens, five
repeats and one or two calls for each sample, so the cost of each
synchronize call sets most of its times, and 2 of its 7 predictions missed.
Its ceiling comes from a Day 74 gpu-ceilings report of the same day,
105.37 GB/s, made on this host with the same interpreter, libraries and
platform. The numbers describe that moment and are here
only to be verified. A host without torch or MPS can still check a genuine
Apple GPU (Metal) report. The reference uses ``exp64`` and sums the keys
in order, not the libm of the host, so another libm gives the same digests.
"""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy
import pytest

from ai_journey.memory_access_plan import canonical_json_bytes
from ai_journey.memory_access_report import seal_report
from ai_journey.metal_paged_cli import EXIT_OK, EXIT_REJECTED, main
from ai_journey.metal_paged_config import config_from_mapping
from ai_journey.metal_paged_plan import DECLARED, SIDES, plan_mapping, plan_sha256
from ai_journey.metal_paged_source import KERNELS
from ai_journey.metal_paged_verify import MetalPagedVerificationError, verify_report
from test_kernel_metal_runtime import requires_metal
from test_metal_paged_runtime import paged_runtime

ROOT = Path(__file__).resolve().parents[1]
CEILING_SHA256 = "25b1bd64a5fc8d081bb26f6e1f4a4ec1381a5a2f0b38e04b20239be624d4c2bc"
RECORDED_CONFIG = {
    "schema_version": 1,
    "name": "metal-paged-recorded",
    "seed": 86,
    "plan_sha256": "78d19e67d8a735e53ca57a57e379b6ed5e5881f007de6057c5ba6e54b299c672",
    "correctness": {
        "cases": [
            {
                "lengths": [1, 7, 33, 1000],
                "head_dim": 64,
                "inputs": "wide_scores",
                "free_blocks": 2,
            },
            {"lengths": [5, 40], "head_dim": 128, "inputs": "normal", "free_blocks": 1},
        ],
        "repeats": 2,
    },
    "benchmark": {
        "inputs": "normal",
        "shapes": [
            {"batch": 1, "context": 128, "head_dim": 64},
            {"batch": 8, "context": 64, "head_dim": 128},
        ],
        "check_groups": 4,
        "warmup": 1,
        "repeats": 5,
        "target_bytes_per_sample": 1048576,
        "max_runtime_seconds": 120,
    },
    "memory": {"sequences": 4, "max_length": 100, "head_dim": 64, "inputs": "normal"},
    "comparison": {"min_faster_ratio": 1.1},
}
# The canonical report of that run, byte for byte.
RECORDED_REPORT_JSON = (
    '{"backend":"torch.mps.compile_shader","benchmark":{"check_rule":"a timing po'
    "int checks check_groups query rows, spread evenly from the first sequence an"
    'd head to the last; a correctness case and the memory mix check every row","'
    'compulsory":"the bytes that any decode must move, as float32: read K and V o'
    "f every token of every head once, read each query row once and write each ou"
    'tput row once","device":"mps","inputs":"normal","points":[{"batch":1,"check_'
    'groups":4,"checks":{"c1":{"differing_from_rounded_reference":229,"max_abs_er'
    'ror":1.0806408391392242e-07,"max_bound_ratio":0.0006527519205846356},"p1_b16'
    '":{"differing_from_rounded_reference":208,"max_abs_error":7.025029793994442e'
    '-08,"max_bound_ratio":0.0004942739548621434},"p1_b32":{"differing_from_round'
    'ed_reference":229,"max_abs_error":1.0806408391392242e-07,"max_bound_ratio":0'
    '.0006527519205846356},"p1_b8":{"differing_from_rounded_reference":230,"max_a'
    'bs_error":6.343379926887494e-08,"max_bound_ratio":0.00042470141616123426},"t'
    'orch_sdpa":{"differing_from_rounded_reference":214,"max_abs_error":6.6585063'
    '57393179e-08,"max_bound_ratio":0.0012129260554087278}},"compulsory_bytes_per'
    '_call":528384,"context":128,"head_dim":64,"index":0,"k_sha256":"8fa290b3f30b'
    '746cfa23616dd608a602330452869a772215aa52bc1e475b65f1","launches":{"c1":{"act'
    'ive_threads":2048,"extent":[2048],"group_size":[256],"groups":[8],"kernel":"'
    'paged_c1_d64","launched_threads":2048,"padding_threads":0,"threads":[2048],"'
    'threads_per_group":256},"p1_b16":{"active_threads":2048,"extent":[2048],"gro'
    'up_size":[256],"groups":[8],"kernel":"paged_p1_b16_d64","launched_threads":2'
    '048,"padding_threads":0,"threads":[2048],"threads_per_group":256},"p1_b32":{'
    '"active_threads":2048,"extent":[2048],"group_size":[256],"groups":[8],"kerne'
    'l":"paged_p1_b32_d64","launched_threads":2048,"padding_threads":0,"threads":'
    '[2048],"threads_per_group":256},"p1_b8":{"active_threads":2048,"extent":[204'
    '8],"group_size":[256],"groups":[8],"kernel":"paged_p1_b8_d64","launched_thre'
    'ads":2048,"padding_threads":0,"threads":[2048],"threads_per_group":256}},"la'
    'yout":{"blocks":{"16":8,"32":4,"8":16},"dense":true,"groups":8,"head_dim":64'
    ',"heads":8,"lengths_sha256":"50c8ba3a6170f0a2fb6736ece8a603576ef6309a35e8109'
    '11599bc6211b554a9","longest":128,"sequences":1,"shortest":128,"tokens":128},'
    '"placements":{"16":{"block":16,"free_blocks":0,"pool_blocks":8,"tables_sha25'
    '6":"e89f06f08a1864627e16b2f326b81bba265e1fdda016fe4375476fb31b4e234d","used_'
    'blocks":8},"32":{"block":32,"free_blocks":0,"pool_blocks":4,"tables_sha256":'
    '"f68e148e70b6bfbdf5687ac243823ccfe66f0ba41cebdbd9dc74421eeef39cee","used_blo'
    'cks":4},"8":{"block":8,"free_blocks":0,"pool_blocks":16,"tables_sha256":"642'
    '631f1a91c8baa52f37918abb8b93367e44102ddff126c6cf65cb15bcaa01b","used_blocks"'
    ':16}},"q_sha256":"026f981abd3e8d6b0abe601a0758345c7b50d456ce091c184ffbb7924d'
    '332322","reference_sha256":"11a1ac4a7b18eb5fa5740b4015c02eedc423d0da8530a3a3'
    'f82315ac82557274","side_order":["p1_b8","p1_b16","p1_b32","c1","torch_sdpa"]'
    ',"sides":{"c1":{"calls_per_sample":2,"compulsory_bytes_per_call":528384,"eff'
    'ective_gb_per_second":4.545238709677419,"implementation":"c1","iqr_effective'
    '_gb_per_second":[2.7218750804893754,5.517160727151225],"iqr_ns_per_call":983'
    '54.0,"median_ns_per_call":116250.0,"modeled_bytes_per_call":528448,"modeled_'
    'gb_per_second":4.545789247311828,"repeats":5,"samples_ns":[232500,185500,406'
    '666,388250,191542],"timing":{"count":5,"iqr_ns":196708,"max_ns":406666,"medi'
    'an_ns":232500,"min_ns":185500,"p25_ns":191542,"p75_ns":388250},"warmup":1},"'
    'p1_b16":{"calls_per_sample":2,"compulsory_bytes_per_call":528384,"effective_'
    'gb_per_second":3.0877078159240323,"implementation":"p1_b16","iqr_effective_g'
    'b_per_second":[3.053139761646804,4.545238709677419],"iqr_ns_per_call":56812.'
    '5,"median_ns_per_call":171125.0,"modeled_bytes_per_call":528704,"modeled_gb_'
    'per_second":3.0895777940102263,"repeats":5,"samples_ns":[342250,176417,23250'
    '0,346125,470042],"timing":{"count":5,"iqr_ns":113625,"max_ns":470042,"median'
    '_ns":342250,"min_ns":176417,"p25_ns":232500,"p75_ns":346125},"warmup":1},"p1'
    '_b32":{"calls_per_sample":2,"compulsory_bytes_per_call":528384,"effective_gb'
    '_per_second":4.661361751680576,"implementation":"p1_b32","iqr_effective_gb_p'
    'er_second":[3.225945101103839,5.558280078895463],"iqr_ns_per_call":68729.5,"'
    'median_ns_per_call":113354.0,"modeled_bytes_per_call":528576,"modeled_gb_per'
    '_second":4.663055560456622,"repeats":5,"samples_ns":[226708,187709,327584,37'
    '4041,190125],"timing":{"count":5,"iqr_ns":137459,"max_ns":374041,"median_ns"'
    ':226708,"min_ns":187709,"p25_ns":190125,"p75_ns":327584},"warmup":1},"p1_b8"'
    ':{"calls_per_sample":2,"compulsory_bytes_per_call":528384,"effective_gb_per_'
    'second":2.1764708305357723,"implementation":"p1_b8","iqr_effective_gb_per_se'
    'cond":[1.5268455842513997,2.7791400394477317],"iqr_ns_per_call":155937.5,"me'
    'dian_ns_per_call":242771.0,"modeled_bytes_per_call":528960,"modeled_gb_per_s'
    'econd":2.17884343681906,"repeats":5,"samples_ns":[485542,1123750,692125,3802'
    '50,338458],"timing":{"count":5,"iqr_ns":311875,"max_ns":1123750,"median_ns":'
    '485542,"min_ns":338458,"p25_ns":380250,"p75_ns":692125},"warmup":1},"torch_s'
    'dpa":{"calls_per_sample":2,"compulsory_bytes_per_call":528384,"effective_gb_'
    'per_second":2.4901749631811487,"implementation":"torch_sdpa","iqr_effective_'
    'gb_per_second":[2.084009749863928,3.4497248101745153],"iqr_ns_per_call":1003'
    '75.0,"median_ns_per_call":212187.5,"modeled_bytes_per_call":null,"modeled_gb'
    '_per_second":null,"repeats":5,"samples_ns":[229334,306334,424375,941167,5070'
    '84],"timing":{"count":5,"iqr_ns":200750,"max_ns":941167,"median_ns":424375,"'
    'min_ns":229334,"p25_ns":306334,"p75_ns":507084},"warmup":1}},"v_sha256":"c02'
    '77b30b0716b54f5b886a330d6c6e5a28491869e31ee68fdc0f9aeff76d45a"},{"batch":8,"'
    'check_groups":4,"checks":{"c1":{"differing_from_rounded_reference":457,"max_'
    'abs_error":1.5597830804736645e-07,"max_bound_ratio":0.00048527540154889946},'
    '"p1_b16":{"differing_from_rounded_reference":448,"max_abs_error":1.834678279'
    '2999505e-07,"max_bound_ratio":0.0004103106577064246},"p1_b32":{"differing_fr'
    'om_rounded_reference":457,"max_abs_error":1.5597830804736645e-07,"max_bound_'
    'ratio":0.00048527540154889946},"p1_b8":{"differing_from_rounded_reference":4'
    '33,"max_abs_error":1.6577041309084883e-07,"max_bound_ratio":0.00038010494908'
    '052373},"torch_sdpa":{"differing_from_rounded_reference":420,"max_abs_error"'
    ':9.487560337362311e-08,"max_bound_ratio":0.0016663174038364368}},"compulsory'
    '_bytes_per_call":4259840,"context":64,"head_dim":128,"index":1,"k_sha256":"1'
    '10ce66958e838202422289177742b8ef65f76a8cc3db33fcba40bf6db6f72e7","launches":'
    '{"c1":{"active_threads":16384,"extent":[16384],"group_size":[256],"groups":['
    '64],"kernel":"paged_c1_d128","launched_threads":16384,"padding_threads":0,"t'
    'hreads":[16384],"threads_per_group":256},"p1_b16":{"active_threads":16384,"e'
    'xtent":[16384],"group_size":[256],"groups":[64],"kernel":"paged_p1_b16_d128"'
    ',"launched_threads":16384,"padding_threads":0,"threads":[16384],"threads_per'
    '_group":256},"p1_b32":{"active_threads":16384,"extent":[16384],"group_size":'
    '[256],"groups":[64],"kernel":"paged_p1_b32_d128","launched_threads":16384,"p'
    'adding_threads":0,"threads":[16384],"threads_per_group":256},"p1_b8":{"activ'
    'e_threads":16384,"extent":[16384],"group_size":[256],"groups":[64],"kernel":'
    '"paged_p1_b8_d128","launched_threads":16384,"padding_threads":0,"threads":[1'
    '6384],"threads_per_group":256}},"layout":{"blocks":{"16":32,"32":16,"8":64},'
    '"dense":true,"groups":64,"head_dim":128,"heads":8,"lengths_sha256":"faa8239f'
    '3845986c4745df8710c535746dc4e2b2a4de48766fd66c29b5cb14f1","longest":64,"sequ'
    'ences":8,"shortest":64,"tokens":512},"placements":{"16":{"block":16,"free_bl'
    'ocks":0,"pool_blocks":32,"tables_sha256":"a9f947f0a80822cd48841c698ae0312a0e'
    '2eb9c93cd5d00cc36f9f5cae66c443","used_blocks":32},"32":{"block":32,"free_blo'
    'cks":0,"pool_blocks":16,"tables_sha256":"888e621c8f17dc21693d6fd010a82500a7a'
    '1925a31601668a00d48752ac16770","used_blocks":16},"8":{"block":8,"free_blocks'
    '":0,"pool_blocks":64,"tables_sha256":"035f515f4857aa0363fd08515636526eb815f1'
    'bd4ad4bf1c0b27f449a350829f","used_blocks":64}},"q_sha256":"caee63a0b2616f279'
    '64665c9729e98b86733b11b8c7e4afba09e251a7c3ffbe9","reference_sha256":"98a40c7'
    'eb279ec84de86b7a6fbe735fc9bf0d8068b4b230dc4d031d4dc6d72d1","side_order":["p1'
    '_b8","p1_b16","p1_b32","c1","torch_sdpa"],"sides":{"c1":{"calls_per_sample":'
    '1,"compulsory_bytes_per_call":4259840,"effective_gb_per_second":22.162657121'
    '451762,"implementation":"c1","iqr_effective_gb_per_second":[8.87466666666666'
    '6,24.51128079129529],"iqr_ns_per_call":306209.0,"median_ns_per_call":192208.'
    '0,"modeled_bytes_per_call":4260352,"modeled_gb_per_second":22.16532090235578'
    ',"repeats":5,"samples_ns":[480000,168333,1048417,173791,192208],"timing":{"c'
    'ount":5,"iqr_ns":306209,"max_ns":1048417,"median_ns":192208,"min_ns":168333,'
    '"p25_ns":173791,"p75_ns":480000},"warmup":1},"p1_b16":{"calls_per_sample":1,'
    '"compulsory_bytes_per_call":4259840,"effective_gb_per_second":22.68889480692'
    '41,"implementation":"p1_b16","iqr_effective_gb_per_second":[22.4202105263157'
    '9,23.336346355065437],"iqr_ns_per_call":7459.0,"median_ns_per_call":187750.0'
    ',"modeled_bytes_per_call":4261376,"modeled_gb_per_second":22.697075898801597'
    ',"repeats":5,"samples_ns":[231625,182541,165208,190000,187750],"timing":{"co'
    'unt":5,"iqr_ns":7459,"max_ns":231625,"median_ns":187750,"min_ns":165208,"p25'
    '_ns":182541,"p75_ns":190000},"warmup":1},"p1_b32":{"calls_per_sample":1,"com'
    'pulsory_bytes_per_call":4259840,"effective_gb_per_second":21.915575562700965'
    ',"implementation":"p1_b32","iqr_effective_gb_per_second":[19.362909090909092'
    ',22.34670163934426],"iqr_ns_per_call":29375.0,"median_ns_per_call":194375.0,'
    '"modeled_bytes_per_call":4260864,"modeled_gb_per_second":21.920843729903538,'
    '"repeats":5,"samples_ns":[220000,177792,239083,194375,190625],"timing":{"cou'
    'nt":5,"iqr_ns":29375,"max_ns":239083,"median_ns":194375,"min_ns":177792,"p25'
    '_ns":190625,"p75_ns":220000},"warmup":1},"p1_b8":{"calls_per_sample":1,"comp'
    'ulsory_bytes_per_call":4259840,"effective_gb_per_second":24.83263573935246,"'
    'implementation":"p1_b8","iqr_effective_gb_per_second":[21.628164380223193,24'
    '.905373565402446],"iqr_ns_per_call":25917.0,"median_ns_per_call":171542.0,"m'
    'odeled_bytes_per_call":4262400,"modeled_gb_per_second":24.847559198330437,"r'
    'epeats":5,"samples_ns":[665458,171041,169125,196958,171542],"timing":{"count'
    '":5,"iqr_ns":25917,"max_ns":665458,"median_ns":171542,"min_ns":169125,"p25_n'
    's":171041,"p75_ns":196958},"warmup":1},"torch_sdpa":{"calls_per_sample":1,"c'
    'ompulsory_bytes_per_call":4259840,"effective_gb_per_second":18.6188328263226'
    ',"implementation":"torch_sdpa","iqr_effective_gb_per_second":[17.74319714432'
    '0924,18.897682507009264],"iqr_ns_per_call":14667.0,"median_ns_per_call":2287'
    '92.0,"modeled_bytes_per_call":null,"modeled_gb_per_second":null,"repeats":5,'
    '"samples_ns":[240083,274083,225292,228792,225416],"timing":{"count":5,"iqr_n'
    's":14667,"max_ns":274083,"median_ns":228792,"min_ns":225292,"p25_ns":225416,'
    '"p75_ns":240083},"warmup":1}},"v_sha256":"28571e07598456d892ec21a8b191953afe'
    '3ca06c67f5ad198b38d6f5a5190767"}],"sides":["p1_b8","p1_b16","p1_b32","c1","t'
    'orch_sdpa"],"synchronization":"torch.mps.synchronize() before the first and '
    "before the second clock reading of every sample; untimed warmups of each sid"
    "e first; repeat r starts with side r mod S, so the order shifts by one side "
    'every repeat","torch_call":"torch.nn.functional.scaled_dot_product_attention'
    "(q, k, v, scale=s) on views of the device rows: q of shape B x 8 x 1 x D, an"
    "d k and v of shape B x 8 x L x D over the contiguous cache, with s the float"
    '32 scale of the head dimension, on the MPS device","traffic_model":{"c1":"th'
    'e compulsory bytes plus each group\'s base and length, 8 bytes","p1":"the com'
    "pulsory bytes plus the table: each group reads the 4-byte table entry of eve"
    'ry block of its sequence, and its length and table start","torch_sdpa":"no m'
    'odel, because PyTorch does not name its kernel"},"vendor_bound":"|o - o_ref|'
    " <= 2**-14 a + 2**-100 for each output value of torch.nn.functional.scaled_d"
    "ot_product_attention: a sanity bound only, because PyTorch names no kernel a"
    'nd no derived bound applies"},"ceiling":{"buffer_bytes":268435456,"config_sh'
    'a256":"b3f1096b3691a46d5a77068639ba57389194a3d07a06bfc16f5693cf52215199","de'
    'finition":"the bandwidth ceiling of a verified Day 74 gpu-ceilings report: t'
    "he better median GB/s of stream_copy and stream_read_reduce at its largest b"
    'uffer, on the host that made it; not a vendor peak and not a hardware limit"'
    ',"environment":{"macos_version":"27.2.1","numpy_version":"1.26.4","platform_'
    'machine":"arm64","platform_system":"Darwin","python_implementation":"CPython'
    '","python_version":"3.11.14","torch_version":"2.15.0"},"gb_per_second":105.3'
    '67976134401,"kernel":"stream_read_reduce","label":"host-specific Apple GPU ('
    'Metal) measurement","load_average_after":[8.41162109375,11.5078125,16.387207'
    '03125],"load_average_before":[8.8388671875,11.74169921875,16.5546875],"measu'
    'red":true,"report_sha256":"25b1bd64a5fc8d081bb26f6e1f4a4ec1381a5a2f0b38e04b2'
    '0239be624d4c2bc","source":"gpu_ceilings"},"config":{"benchmark":{"check_grou'
    'ps":4,"inputs":"normal","max_runtime_seconds":120,"repeats":5,"shapes":[{"ba'
    'tch":1,"context":128,"head_dim":64},{"batch":8,"context":64,"head_dim":128}]'
    ',"target_bytes_per_sample":1048576,"warmup":1},"comparison":{"min_faster_rat'
    'io":1.1},"correctness":{"cases":[{"free_blocks":2,"head_dim":64,"inputs":"wi'
    'de_scores","lengths":[1,7,33,1000]},{"free_blocks":1,"head_dim":128,"inputs"'
    ':"normal","lengths":[5,40]}],"repeats":2},"memory":{"head_dim":64,"inputs":"'
    'normal","max_length":100,"sequences":4},"name":"metal-paged-recorded","plan_'
    'sha256":"78d19e67d8a735e53ca57a57e379b6ed5e5881f007de6057c5ba6e54b299c672","'
    'schema_version":1,"seed":86},"config_sha256":"43831ff2497a2e0321032c56f82b59'
    'a53b048a36e8691bf1a1f05b162eec82a8","correctness":{"bound":"|o - o_ref| <= a'
    " (2 E / (1 - E) (1 + u) + u + R) + 4 (L + 2 T + 2) 2**-126 vmax + 2**-125 fo"
    "r each output value, where a = sum_j P_j |v_jc|, vmax = max_j |v_jc|, E = (1"
    " + A)(1 + gamma_(L + 2 T + 64)) - 1, A = exp(D) (1 + EXP_ERROR)**(T + 1) (1 "
    "+ u)**(2 T + 2) - 1, D = 2 (g + r) + 2 u (S + 2 g), g = gamma_(d + 2) * scal"
    "e * |q| max_j |k_j| for the head dimension d, r = the same with the unit 2**"
    "-53, S = max - min of the float64 scores, T = ceil(ceil(L / 8) / 8) + 1 onli"
    "ne steps, u = 2**-24, EXP_ERROR = 4 * 2**-23 and R = 4 gamma_(L + 70) for th"
    "e unit 2**-53; one bound covers P1 at every block size and C1, because P1 at"
    ' 8 tokens has the most steps","cases":[{"bound_sha256":"e6d8f76746dc0edfb7f1'
    '87fbd6023e9767733dfb9072ab82c50c8ebfae606292","case":{"free_blocks":2,"head_'
    'dim":64,"inputs":"wide_scores","lengths":[1,7,33,1000]},"contiguous":{"senti'
    'nel_rows":23768,"stride":1003},"index":0,"k_sha256":"72c309be6a39b8cb6b37691'
    'cd113e37731e20939b6eb3f930771ccb01e4be463","layout":{"blocks":{"16":68,"32":'
    '36,"8":132},"dense":false,"groups":32,"head_dim":64,"heads":8,"lengths_sha25'
    '6":"fe33447bd5726647efcbd72e40cffc910113def9a5698a8204a3e162b292674a","longe'
    'st":1000,"sequences":4,"shortest":1,"tokens":1041},"max_score":99.5990230269'
    '9331,"outputs":{"c1":{"buffer_sha256":"60a3e257c27b2088b3f8a73c47ae448858b01'
    '16c61db6b57d9c00aff35e3d6d6","differing_from_rounded_reference":764,"identic'
    'al_repeats":true,"launch":{"active_threads":8192,"extent":[8192],"group_size'
    '":[256],"groups":[32],"kernel":"paged_c1_d64","launched_threads":8192,"paddi'
    'ng_threads":0,"threads":[8192],"threads_per_group":256},"max_abs_error":6.89'
    '7555813512035e-06,"max_bound_ratio":0.0034224127859317946},"p1_b16":{"buffer'
    '_sha256":"c97f96702e331a8450fe98982ea615be54f9a8989c46a35fc5ffcf0b958a051f",'
    '"differing_from_rounded_reference":799,"identical_repeats":true,"launch":{"a'
    'ctive_threads":8192,"extent":[8192],"group_size":[256],"groups":[32],"kernel'
    '":"paged_p1_b16_d64","launched_threads":8192,"padding_threads":0,"threads":['
    '8192],"threads_per_group":256},"max_abs_error":3.3111364844962132e-06,"max_b'
    'ound_ratio":0.00188098348748613},"p1_b32":{"buffer_sha256":"60a3e257c27b2088'
    'b3f8a73c47ae448858b0116c61db6b57d9c00aff35e3d6d6","differing_from_rounded_re'
    'ference":764,"identical_repeats":true,"launch":{"active_threads":8192,"exten'
    't":[8192],"group_size":[256],"groups":[32],"kernel":"paged_p1_b32_d64","laun'
    'ched_threads":8192,"padding_threads":0,"threads":[8192],"threads_per_group":'
    '256},"max_abs_error":6.897555813512035e-06,"max_bound_ratio":0.0034224127859'
    '317946},"p1_b8":{"buffer_sha256":"592a7147f569e9ca652ee47001242b973358994544'
    'dc851a5a74cec47fca668c","differing_from_rounded_reference":823,"identical_re'
    'peats":true,"launch":{"active_threads":8192,"extent":[8192],"group_size":[25'
    '6],"groups":[32],"kernel":"paged_p1_b8_d64","launched_threads":8192,"padding'
    '_threads":0,"threads":[8192],"threads_per_group":256},"max_abs_error":4.6758'
    '859154061305e-06,"max_bound_ratio":0.0013490932643821353}},"placements":{"16'
    '":{"block":16,"free_blocks":2,"pool_blocks":70,"sentinel_rows":632,"tables_s'
    'ha256":"382b9143beecc4e25aeae37e5bc2452f73b3a45d6b20594c7e37b1df0345b803","u'
    'sed_blocks":68},"32":{"block":32,"free_blocks":2,"pool_blocks":38,"sentinel_'
    'rows":1400,"tables_sha256":"1b95d3001d52abb93f18f4b6484b53b5baf303f0bfe0cb3e'
    '1c73a4dd75800171","used_blocks":36},"8":{"block":8,"free_blocks":2,"pool_blo'
    'cks":134,"sentinel_rows":248,"tables_sha256":"1c7471fa2c7abff9471978a30f5cc7'
    '6cab4be53ab448a00a67c191650fffceee","used_blocks":132}},"q_sha256":"4f8fbaa3'
    'a1ab16bf150e03ddf235168650cec1c15e81b16855df6a7e31000d6b","reference_sha256"'
    ':"2d81c28e30549b43b2b45439e667440340542ae98f9b110b2405eddd3e132204","repeats'
    '":2,"unscaled_exp_overflows":true,"v_sha256":"def27ee2981daea95d30c3fdeb6e56'
    '65ad6fc1651ae8aa555bc07fc5518bd40e"},{"bound_sha256":"cdeffc22d61fa93eb04afb'
    'd1c1f57bbdd943fe85c2388d13ebc1a1fd22d3cdd8","case":{"free_blocks":1,"head_di'
    'm":128,"inputs":"normal","lengths":[5,40]},"contiguous":{"sentinel_rows":328'
    ',"stride":43},"index":1,"k_sha256":"5feaecd6bde726f794b597c5671f4f76cf078e3d'
    '485d6de1fc1f72fd43e9d2d7","layout":{"blocks":{"16":4,"32":3,"8":6},"dense":f'
    'alse,"groups":16,"head_dim":128,"heads":8,"lengths_sha256":"f4837717a1471bea'
    'ce3590681166bf9556445a6111dfb766783968c2a34f13e7","longest":40,"sequences":2'
    ',"shortest":5,"tokens":45},"max_score":2.871431142849977,"outputs":{"c1":{"b'
    'uffer_sha256":"8a17350244f88f510d3af0054400e9b857f42a1c14a939c5a00afb41c0aed'
    '6b5","differing_from_rounded_reference":1756,"identical_repeats":true,"launc'
    'h":{"active_threads":4096,"extent":[4096],"group_size":[256],"groups":[16],"'
    'kernel":"paged_c1_d128","launched_threads":4096,"padding_threads":0,"threads'
    '":[4096],"threads_per_group":256},"max_abs_error":7.009939748670035e-07,"max'
    '_bound_ratio":0.001808224079076625},"p1_b16":{"buffer_sha256":"ca67ed1f25251'
    '1b451bd59badba74692769d87ff0bef1904f0ef30fd388a4c3e","differing_from_rounded'
    '_reference":1639,"identical_repeats":true,"launch":{"active_threads":4096,"e'
    'xtent":[4096],"group_size":[256],"groups":[16],"kernel":"paged_p1_b16_d128",'
    '"launched_threads":4096,"padding_threads":0,"threads":[4096],"threads_per_gr'
    'oup":256},"max_abs_error":2.716224742072004e-07,"max_bound_ratio":0.00060453'
    '41404026359},"p1_b32":{"buffer_sha256":"8a17350244f88f510d3af0054400e9b857f4'
    '2a1c14a939c5a00afb41c0aed6b5","differing_from_rounded_reference":1756,"ident'
    'ical_repeats":true,"launch":{"active_threads":4096,"extent":[4096],"group_si'
    'ze":[256],"groups":[16],"kernel":"paged_p1_b32_d128","launched_threads":4096'
    ',"padding_threads":0,"threads":[4096],"threads_per_group":256},"max_abs_erro'
    'r":7.009939748670035e-07,"max_bound_ratio":0.001808224079076625},"p1_b8":{"b'
    'uffer_sha256":"7884a24e63576ce740c5b83c77796dae186508c18ec0e5539dd55e798451c'
    '3a7","differing_from_rounded_reference":1626,"identical_repeats":true,"launc'
    'h":{"active_threads":4096,"extent":[4096],"group_size":[256],"groups":[16],"'
    'kernel":"paged_p1_b8_d128","launched_threads":4096,"padding_threads":0,"thre'
    'ads":[4096],"threads_per_group":256},"max_abs_error":3.493184457248333e-07,"'
    'max_bound_ratio":0.0007386832915526582}},"placements":{"16":{"block":16,"fre'
    'e_blocks":1,"pool_blocks":5,"sentinel_rows":280,"tables_sha256":"c629d8dbcca'
    'c6afc7e69c8269e2d2fa594a278bbf027becf4c8e3afcc930b165","used_blocks":4},"32"'
    ':{"block":32,"free_blocks":1,"pool_blocks":4,"sentinel_rows":664,"tables_sha'
    '256":"ad5dc1478de06a4c2728ea528bd9361a4b945e92a414bf4d180cedaaeaa5f4cc","use'
    'd_blocks":3},"8":{"block":8,"free_blocks":1,"pool_blocks":7,"sentinel_rows":'
    '88,"tables_sha256":"67b3c483633fd8989f330c182b53f3b5ae78aad18d86b7f882ad8f4d'
    'b688ada6","used_blocks":6}},"q_sha256":"63ceaf5001228b97b6e29f5c6b62bae9f356'
    '4c0bc7c7b750adee99e9e417415f","reference_sha256":"25aafeede1752b9244caf11553'
    '422c6e30e66c4b1dad1a715c7f9ff7a82222f3","repeats":2,"unscaled_exp_overflows"'
    ':false,"v_sha256":"22c210b78a11a12b10b640a8469ccc30455ae734f6dcbff7f434902b0'
    'f505d11"}],"contiguous_pad_rows":3,"distributions":{"normal":"q, k and v fro'
    'm a standard normal, drawn as float32","offset_values":"q and k from a stand'
    "ard normal, drawn as float32, and v from 1000 plus a standard normal, rounde"
    'd to float32","wide_scores":"q and k from 5 times a standard normal and v fr'
    "om a standard normal, drawn in float64 and rounded to float32; the scores of"
    " long contexts reach past 88.7, where a float32 exp with no max subtraction "
    'overflows"},"heads":8,"output_guard_rows":4,"reference":"float64 decode atte'
    "ntion of the float32 inputs for each sequence and head: s = scale * sum_c q_"
    "c k_c in column order with the float32 scale of the head dimension, the max "
    "over the keys, w = exp64(s - max), and o = sum_j w_j v_j / sum_j w_j with th"
    'e keys added in order","rules":"every guard row of O keeps its sentinel in e'
    "very repeat; every output is finite; every value is within its bound of the "
    "reference; identical_repeats and differing_from_rounded_reference are measur"
    'ed","sentinel_float32_bits":2143289344,"sentinels":"every free block, every '
    "slot past the length in a last block and every pad row of the contiguous cac"
    'he holds the quiet-NaN sentinel 0x7fc00000"},"environment":{"macos_version":'
    '"27.2.1","numpy_version":"1.26.4","platform_machine":"arm64","platform_syste'
    'm":"Darwin","python_implementation":"CPython","python_version":"3.11.14","to'
    'rch_version":"2.15.0"},"evidence_boundary":{"apple_gpu_metal_this_host":true'
    ',"cuda_kernel_executed":false,"hardware_counters_used":false,"host_specific"'
    ':true,"nvidia_gpu_used":false,"occupancy_measured":false,"paper_numbers_meas'
    'ured":false,"portable_performance_claim":false,"production_claim":false,"ser'
    'ving_throughput_measured":false,"statement":"These are wall-clock timings an'
    "d allocator readings on the Apple GPU of the host that made this report, at "
    "the recorded load averages. P1 and C1 came from torch.mps.compile_shader, an"
    "d the PyTorch call ran on the MPS device. PyTorch does not report which kern"
    "els it ran, so its numbers name the call, not a kernel. The ceiling comes fr"
    "om a separate gpu-ceilings run with its own load averages. No hardware count"
    "er was read, and each byte count of a model is a model. No CUDA kernel ran, "
    "no NVIDIA GPU was used, and vLLM did not run. The paper numbers in the plan "
    "are declared inputs, not results of this host. These numbers do not measure "
    'or predict vLLM, CUDA, NVIDIA, serving or production performance.","vendor_k'
    'ernel_known":false,"vendor_peak_claimed":false,"vllm_executed":false},"exp_p'
    'robe":{"arguments":"precise::exp at 2**18 float32 arguments: 262136 evenly s'
    "paced from -104 to 0, then the extremes -3.4028234663852886e+38, -1e+30, -10"
    '00.0, -200.0, -150.0, -105.0, -87.5, -0.0","arguments_sha256":"ef74306503b0b'
    'f88378fecc220238ffe4510b9ce6992098cb47e1e39804aab8d","count":262144,"exp_err'
    'or":4.76837158203125e-07,"exp_ulps":4,"holds":true,"max_relative_error":1.61'
    '439084446152e-07,"max_ulps":1.4061690587550402,"normal_results":220136,"resu'
    'lts_sha256":"918b6099a06c5fc92292905d92d8968e8f6b44a6cc1e883b02864e0cc446749'
    '8","rule":"each result whose float64 exp is at least 2**-126 has a relative '
    "error of at most EXP_ERROR = 4 * 2**-23; each smaller result is within 2**-1"
    '26 of it","tiny_max_abs_error":1.1751589259924035e-38,"tiny_nonzero":0,"tiny'
    '_results":42008},"host_load":{"after":[10.4892578125,13.578125,13.7978515625'
    '],"before":[10.4892578125,13.578125,13.7978515625],"source":"os.getloadavg()'
    ": the 1, 5 and 15 minute load averages that uptime prints, read before the c"
    'hecks and after the last sample"},"kind":"metal_paged_attention","label":"ho'
    'st-specific Apple GPU (Metal) measurement","measured":true,"measurement_scop'
    'e":"apple_gpu_metal_this_host","memory":{"cannot_show":"which allocated byte'
    "s hold a token: pad rows and the unused slots of a last block count as alloc"
    "ated; whether the system backs each page of an allocation with physical memo"
    "ry; a buffer that lives and dies between two polls; threadgroup memory, regi"
    "sters and other on-chip storage; memory that Metal or the operating system h"
    "olds outside these two counters; which kernel PyTorch ran; the driver counte"
    "r grows in large heaps, so it is coarse; and a serving system that allocates"
    ' one pool for all requests in advance, which this lab does not model","const'
    'ruction":{"c1":"K and V padded to the longest length, 2 * 8 * max_s L_s * D '
    "* 4 bytes for each sequence; the bases, 4 bytes for each sequence and head; "
    'the lengths, 4 bytes for each sequence; the query rows and the output","p1":'
    '"a pool of exactly the blocks of the mix, sum_s ceil(L_s / B) blocks of 2 * '
    "8 * B * D * 4 bytes for K and V; the table, 4 bytes for each block; the tabl"
    "e starts and the lengths, 8 bytes for each sequence; the query rows and the "
    'output, 2 * 8 * D * 4 bytes for each sequence","torch_sdpa":"K and V padded '
    "with zeros to the longest length, as for C1; a boolean mask of max_s L_s byt"
    "es for each sequence; the query rows, and the output that the call returns; "
    'any scratch of the call is not known by construction"},"measures":"torch.mps'
    ".current_allocated_memory() is the bytes of live tensors in the PyTorch MPS "
    "allocator, rounded up to its blocks; torch.mps.driver_allocated_memory() is "
    "the bytes that the Metal driver holds for this process, with the allocator c"
    "ache and the buffers of the MPS frameworks; each side runs alone after torch"
    ".mps.empty_cache(), and a second thread polls both counters from just before"
    " its call until the call ends; peak_during_call is the largest value of thos"
    "e polls and of one more reading after the call ends, and polls counts that r"
    "eading too; a kernel side allocates its output before its call, but the PyTo"
    "rch call allocates its own output, so allocated_current_bytes of the PyTorch"
    ' side does not include that output","mix":{"allocated_over_contiguous":{"p1_'
    'b16":0.4548753550015778,"p1_b32":0.5760492268854528,"p1_b8":0.43467970968759'
    '86},"checks":{"c1":{"differing_from_rounded_reference":1740,"max_abs_error":'
    '4.416733572210063e-07,"max_bound_ratio":0.002580595801120475},"p1_b16":{"dif'
    'fering_from_rounded_reference":1669,"max_abs_error":2.591645540395149e-07,"m'
    'ax_bound_ratio":0.0015806845787954223},"p1_b32":{"differing_from_rounded_ref'
    'erence":1740,"max_abs_error":4.416733572210063e-07,"max_bound_ratio":0.00258'
    '0595801120475},"p1_b8":{"differing_from_rounded_reference":1587,"max_abs_err'
    'or":2.839388761888273e-07,"max_bound_ratio":0.001535215341521268},"torch_sdp'
    'a":{"differing_from_rounded_reference":1580,"max_abs_error":5.16357480107032'
    '5e-07,"max_bound_ratio":0.004598702725406639}},"k_sha256":"fcecba299c7b5c05b'
    'e4f6975b46ea285c3d377977c0f31c456a89b2b7bc394fa","kv_over_contiguous":{"p1_b'
    '16":0.4489795918367347,"p1_b32":0.5714285714285714,"p1_b8":0.428571428571428'
    '55},"layout":{"blocks":{"16":11,"32":7,"8":21},"dense":false,"groups":32,"he'
    'ad_dim":64,"heads":8,"lengths_sha256":"29bbbe4e296b66a7f48ad257fc9723c4d6ce6'
    '6c8f2c619c5fbb476a9108fa9e0","longest":98,"sequences":4,"shortest":11,"token'
    's":152},"lengths":[11,31,98,12],"placements":{"16":{"block":16,"free_blocks"'
    ':0,"pool_blocks":11,"tables_sha256":"9448bb7f4ed14ba6b9a62ca498a01b3aa1629a4'
    'a86e2e039fa82a48fd0c72b68","used_blocks":11},"32":{"block":32,"free_blocks":'
    '0,"pool_blocks":7,"tables_sha256":"83fa7cc1cc3485dc97e8c391ad8d28585f2a4675d'
    'c9b7b154ba260c1eda04f86","used_blocks":7},"8":{"block":8,"free_blocks":0,"po'
    'ol_blocks":21,"tables_sha256":"e7b16ac67093ee99f79dab6660a0cf8bce8e5e6d6093f'
    '0f8acd21b6a594be93f","used_blocks":21}},"q_sha256":"4ea5f75849176c527c1ce57c'
    '61f3dc1da4cb2f800bf07550476cebd63d03d688","reference_sha256":"476b8c606dfced'
    '73b07fcf4594e7ae69652b6bb1d88fecab2ad5637b9a096169","sides":{"c1":{"allocate'
    'd_current_bytes":1622528,"construction":"K and V padded to the longest lengt'
    "h, 2 * 8 * max_s L_s * D * 4 bytes for each sequence; the bases, 4 bytes for"
    " each sequence and head; the lengths, 4 bytes for each sequence; the query r"
    'ows and the output","construction_bytes":{"index":144,"kv":1605632,"query_ou'
    'tput":16384},"known_construction_bytes":1622160,"peak_current_over_allocatio'
    'n_bytes":0,"peak_driver_over_before_bytes":8388608,"readings":{"after_alloca'
    'tion":{"current_bytes":1622528,"driver_bytes":8880128},"after_call":{"curren'
    't_bytes":1622528,"driver_bytes":8880128},"before":{"current_bytes":0,"driver'
    '_bytes":491520},"peak_during_call":{"current_bytes":1622528,"driver_bytes":8'
    '880128},"polls":24221}},"p1_b16":{"allocated_current_bytes":738048,"construc'
    'tion":"a pool of exactly the blocks of the mix, sum_s ceil(L_s / B) blocks o'
    "f 2 * 8 * B * D * 4 bytes for K and V; the table, 4 bytes for each block; th"
    "e table starts and the lengths, 8 bytes for each sequence; the query rows an"
    'd the output, 2 * 8 * D * 4 bytes for each sequence","construction_bytes":{"'
    'index":76,"kv":720896,"query_output":16384},"known_construction_bytes":73735'
    '6,"peak_current_over_allocation_bytes":0,"peak_driver_over_before_bytes":838'
    '8608,"readings":{"after_allocation":{"current_bytes":738048,"driver_bytes":8'
    '880128},"after_call":{"current_bytes":738048,"driver_bytes":8880128},"before'
    '":{"current_bytes":0,"driver_bytes":491520},"peak_during_call":{"current_byt'
    'es":738048,"driver_bytes":8880128},"polls":23687}},"p1_b32":{"allocated_curr'
    'ent_bytes":934656,"construction":"a pool of exactly the blocks of the mix, s'
    "um_s ceil(L_s / B) blocks of 2 * 8 * B * D * 4 bytes for K and V; the table,"
    " 4 bytes for each block; the table starts and the lengths, 8 bytes for each "
    "sequence; the query rows and the output, 2 * 8 * D * 4 bytes for each sequen"
    'ce","construction_bytes":{"index":60,"kv":917504,"query_output":16384},"know'
    'n_construction_bytes":933948,"peak_current_over_allocation_bytes":0,"peak_dr'
    'iver_over_before_bytes":8388608,"readings":{"after_allocation":{"current_byt'
    'es":934656,"driver_bytes":8880128},"after_call":{"current_bytes":934656,"dri'
    'ver_bytes":8880128},"before":{"current_bytes":0,"driver_bytes":491520},"peak'
    '_during_call":{"current_bytes":934656,"driver_bytes":8880128},"polls":25076}'
    '},"p1_b8":{"allocated_current_bytes":705280,"construction":"a pool of exactl'
    "y the blocks of the mix, sum_s ceil(L_s / B) blocks of 2 * 8 * B * D * 4 byt"
    "es for K and V; the table, 4 bytes for each block; the table starts and the "
    "lengths, 8 bytes for each sequence; the query rows and the output, 2 * 8 * D"
    ' * 4 bytes for each sequence","construction_bytes":{"index":116,"kv":688128,'
    '"query_output":16384},"known_construction_bytes":704628,"peak_current_over_a'
    'llocation_bytes":0,"peak_driver_over_before_bytes":8388608,"readings":{"afte'
    'r_allocation":{"current_bytes":705280,"driver_bytes":8880128},"after_call":{'
    '"current_bytes":705280,"driver_bytes":8880128},"before":{"current_bytes":0,"'
    'driver_bytes":491520},"peak_during_call":{"current_bytes":705280,"driver_byt'
    'es":8880128},"polls":24468}},"torch_sdpa":{"allocated_current_bytes":1614336'
    ',"construction":"K and V padded with zeros to the longest length, as for C1;'
    " a boolean mask of max_s L_s bytes for each sequence; the query rows, and th"
    "e output that the call returns; any scratch of the call is not known by cons"
    'truction","construction_bytes":{"index":392,"kv":1605632,"query_output":1638'
    '4},"known_construction_bytes":1622408,"peak_current_over_allocation_bytes":2'
    '2528,"peak_driver_over_before_bytes":8388608,"readings":{"after_allocation":'
    '{"current_bytes":1614336,"driver_bytes":8880128},"after_call":{"current_byte'
    's":1622528,"driver_bytes":8880128},"before":{"current_bytes":0,"driver_bytes'
    '":491520},"peak_during_call":{"current_bytes":1636864,"driver_bytes":8880128'
    '},"polls":54504}}},"tokens":{"contiguous":{"allocated_tokens":392,"pad_token'
    's":240,"token_share":0.3877551020408163},"paged":{"16":{"allocated_tokens":1'
    '76,"blocks":11,"token_share":0.8636363636363636,"waste_tokens":24},"32":{"al'
    'located_tokens":224,"blocks":7,"token_share":0.6785714285714286,"waste_token'
    's":72},"8":{"allocated_tokens":168,"blocks":21,"token_share":0.9047619047619'
    '048,"waste_tokens":16}},"tokens":152},"v_sha256":"65ff15436392a493e84d512786'
    '90684fd5e5612663eabf651a59ffc420d2adea"}},"percentile_method":"nearest rank:'
    " sorted samples[ceil(p * n / 100) - 1] for p in 25, 50 and 75; median is p50"
    ' and IQR is p75 - p25; no interpolation","plan":{"declared":[{"quantity":"at'
    "tention kernel latency of the paged kernel of vLLM over the FasterTransforme"
    'r kernel, on NVIDIA GPUs","source":"W. Kwon and others, Efficient Memory Man'
    "agement for Large Language Model Serving with PagedAttention, SOSP 2023, sec"
    'tion 7.1, kernel microbenchmark","status":"declared","value":"20 to 26 perce'
    'nt higher"},{"quantity":"the default block size of vLLM","source":"W. Kwon a'
    "nd others, Efficient Memory Management for Large Language Model Serving with"
    ' PagedAttention, SOSP 2023, section 7.2, impact of block size","status":"dec'
    'lared","value":"16 tokens"},{"quantity":"share of the KV cache memory that h'
    'olds token states in the earlier systems of the paper","source":"W. Kwon and'
    " others, Efficient Memory Management for Large Language Model Serving with P"
    'agedAttention, SOSP 2023, section 1 and figure 2","status":"declared","value'
    '":"20.4 to 38.2 percent"}],"kernels":{"paged_c1_d128":"43387fa165de03cb5eb2f'
    '6db67e2d4b1808592290a4d1ecd00b048a9a34f2560","paged_c1_d64":"67a2358ec495f54'
    '2e163bfda920aef2fa62af0cc81b05d7c4da7bb75a55543bb","paged_p1_b16_d128":"71ac'
    'af31389d5c29e8fbc8e2c2a67af30f7639563f2298d76e9eb2a187f0dcac","paged_p1_b16_'
    'd64":"b4714eec144c2ab499c70ce72d570e9e4814b7a365f93b26c522e849823e10b2","pag'
    'ed_p1_b32_d128":"38eee8d553738974aa2c6613ac6d10b7d16e70f8bd55ac4bb18f2c04a6b'
    '7265d","paged_p1_b32_d64":"5fca70fec5df9a8b6a3c04e17daed47445fe515af67c5e884'
    '7f6b038c7c861c7","paged_p1_b8_d128":"e12e1de5c9ffc1f0967173dd404d2ddfc75cfcd'
    'de4de099639bc6e81ed935000","paged_p1_b8_d64":"15dcf5deaec21b3d7b8b99ce87110d'
    '1f32c76441c14a7ace9f74780480a4d1eb"},"sha256":"78d19e67d8a735e53ca57a57e379b'
    '6ed5e5881f007de6057c5ba6e54b299c672","sides":["p1_b8","p1_b16","p1_b32","c1"'
    ',"torch_sdpa"],"steps":[{"base":"c1","batches":[1,8,32],"change":"Read K and'
    " V through the block table, in blocks of 32 tokens that sit in a shuffled or"
    "der in the pool. Every other operation of C1 stays the same, in the same ord"
    'er.","first":"p1_b32","hypothesis":"P1 adds one dependent read of a 4-byte t'
    "able entry for each block of 32 tokens, beside 2 * 32 * D * 4 bytes of K and"
    " V, and each block is one run of 32 rows. P1 at 32 tokens is within the 1.1 "
    'rule of C1 at every point.","predicted":["no_clear_difference"],"step":"p1_b'
    '32_over_c1"},{"base":"c1","batches":[1,8,32],"change":"Use blocks of 16 toke'
    "ns, the declared default block size of vLLM. Two lanes share each token, one"
    " shuffle adds the two halves of each score, and each SIMD group takes twice "
    'the steps of C1.","first":"p1_b16","hypothesis":"The paper declares 20 to 26'
    " percent higher attention kernel latency for its paged kernel than for Faste"
    "rTransformer on NVIDIA GPUs; that number is an input, not a result of this h"
    "ost. Here the bytes stay the same and the steps double, so P1 at 16 tokens i"
    's not faster than C1 at any point.","predicted":["no_clear_difference","slow'
    'er"],"step":"p1_b16_over_c1"},{"base":"p1_b32","batches":[1],"change":"Use b'
    "locks of 8 tokens. Four lanes share each token, two shuffles add the parts o"
    "f each score, and each SIMD group takes four times the steps of P1 at 32 tok"
    'ens.","first":"p1_b8","hypothesis":"At batch 1 only 8 groups run, one for ea'
    "ch head, so the GPU cannot hide the latency of each step. Four times the ste"
    "ps make P1 at 8 tokens slower than P1 at 32 tokens by 1.1 or more at every p"
    'oint of batch 1.","predicted":["slower"],"step":"p1_b8_over_p1_b32_at_batch_'
    '1"},{"base":"p1_b32","batches":[32],"change":"Use blocks of 8 tokens at batc'
    'h 32, the same change as the step before at the largest batch.","first":"p1_'
    'b8","hypothesis":"At batch 32, 256 groups run, and the K and V bytes set the'
    " time. The bytes do not change, so P1 at 8 tokens is within the 1.1 rule of "
    'P1 at 32 tokens at every point of batch 32.","predicted":["no_clear_differen'
    'ce"],"step":"p1_b8_over_p1_b32_at_batch_32"},{"base":"torch_sdpa","batches":'
    '[1,8,32],"change":"Compare the contiguous kernel with the PyTorch call on th'
    'e same contiguous cache.","first":"c1","hypothesis":"C1 uses scalar fma and '
    "one group for each sequence and head, and it does not split a long context a"
    'cross groups. C1 is slower than the PyTorch call at every point.","predicted'
    '":["slower"],"step":"c1_over_torch"}],"torch_call":"torch.nn.functional.scal'
    "ed_dot_product_attention(q, k, v, scale=s) on views of the device rows: q of"
    " shape B x 8 x 1 x D, and k and v of shape B x 8 x L x D over the contiguous"
    ' cache, with s the float32 scale of the head dimension, on the MPS device"},'
    '"planned_work":{"benchmark_points":2,"calls":90,"compulsory_bytes":159498240'
    ',"correctness_cases":2,"correctness_launches":16,"memory_sequences":4,"sides'
    '_per_point":5,"timed_samples":50},"report_sha256":"870913aee97bb39bfd1c027f1'
    'eb26d3b34544861127e0aa6e234260d29dc7fb1","run":{"elapsed_ns":712597041,"max_'
    'runtime_ns":120000000000,"timed_ns":16315916},"schema_version":1,"shaders":{'
    '"admissions":[{"admitted":true,"allowed_threads":1024,"declared_threadgroup_'
    'bytes":2368,"kernel":"paged_p1_b8_d64","reason":null,"required_threads":256,'
    '"static_threadgroup_bytes":2368,"thread_execution_width":32},{"admitted":tru'
    'e,"allowed_threads":1024,"declared_threadgroup_bytes":2368,"kernel":"paged_p'
    '1_b16_d64","reason":null,"required_threads":256,"static_threadgroup_bytes":2'
    '368,"thread_execution_width":32},{"admitted":true,"allowed_threads":1024,"de'
    'clared_threadgroup_bytes":2368,"kernel":"paged_p1_b32_d64","reason":null,"re'
    'quired_threads":256,"static_threadgroup_bytes":2368,"thread_execution_width"'
    ':32},{"admitted":true,"allowed_threads":1024,"declared_threadgroup_bytes":23'
    '68,"kernel":"paged_c1_d64","reason":null,"required_threads":256,"static_thre'
    'adgroup_bytes":2368,"thread_execution_width":32},{"admitted":true,"allowed_t'
    'hreads":1024,"declared_threadgroup_bytes":4672,"kernel":"paged_p1_b8_d128","'
    'reason":null,"required_threads":256,"static_threadgroup_bytes":4672,"thread_'
    'execution_width":32},{"admitted":true,"allowed_threads":1024,"declared_threa'
    'dgroup_bytes":4672,"kernel":"paged_p1_b16_d128","reason":null,"required_thre'
    'ads":256,"static_threadgroup_bytes":4672,"thread_execution_width":32},{"admi'
    'tted":true,"allowed_threads":1024,"declared_threadgroup_bytes":4672,"kernel"'
    ':"paged_p1_b32_d128","reason":null,"required_threads":256,"static_threadgrou'
    'p_bytes":4672,"thread_execution_width":32},{"admitted":true,"allowed_threads'
    '":1024,"declared_threadgroup_bytes":4672,"kernel":"paged_c1_d128","reason":n'
    'ull,"required_threads":256,"static_threadgroup_bytes":4672,"thread_execution'
    '_width":32},{"admitted":true,"allowed_threads":1024,"declared_threadgroup_by'
    'tes":0,"kernel":"paged_probe_exp","reason":null,"required_threads":256,"stat'
    'ic_threadgroup_bytes":0,"thread_execution_width":32}],"kernels":[{"barriers"'
    ':2,"block":8,"buffers":["o","q","k","v","tables","table_starts","lengths"],"'
    'group_size":256,"head_dim":64,"limits":{"max_threads_per_threadgroup":1024,"'
    'static_threadgroup_memory_bytes":2368,"thread_execution_width":32},"name":"p'
    'aged_p1_b8_d64","source_sha256":"15dcf5deaec21b3d7b8b99ce87110d1f32c76441c14'
    'a7ace9f74780480a4d1eb","summary":"one sequence and head per group; K and V t'
    "hrough the block table in blocks of 8; online softmax in each SIMD group, th"
    'en one merge","threadgroup_bytes":2368,"variant":"p1"},{"barriers":2,"block"'
    ':16,"buffers":["o","q","k","v","tables","table_starts","lengths"],"group_siz'
    'e":256,"head_dim":64,"limits":{"max_threads_per_threadgroup":1024,"static_th'
    'readgroup_memory_bytes":2368,"thread_execution_width":32},"name":"paged_p1_b'
    '16_d64","source_sha256":"b4714eec144c2ab499c70ce72d570e9e4814b7a365f93b26c52'
    '2e849823e10b2","summary":"one sequence and head per group; K and V through t'
    "he block table in blocks of 16; online softmax in each SIMD group, then one "
    'merge","threadgroup_bytes":2368,"variant":"p1"},{"barriers":2,"block":32,"bu'
    'ffers":["o","q","k","v","tables","table_starts","lengths"],"group_size":256,'
    '"head_dim":64,"limits":{"max_threads_per_threadgroup":1024,"static_threadgro'
    'up_memory_bytes":2368,"thread_execution_width":32},"name":"paged_p1_b32_d64"'
    ',"source_sha256":"5fca70fec5df9a8b6a3c04e17daed47445fe515af67c5e8847f6b038c7'
    'c861c7","summary":"one sequence and head per group; K and V through the bloc'
    'k table in blocks of 32; online softmax in each SIMD group, then one merge",'
    '"threadgroup_bytes":2368,"variant":"p1"},{"barriers":2,"block":null,"buffers'
    '":["o","q","k","v","bases","lengths"],"group_size":256,"head_dim":64,"limits'
    '":{"max_threads_per_threadgroup":1024,"static_threadgroup_memory_bytes":2368'
    ',"thread_execution_width":32},"name":"paged_c1_d64","source_sha256":"67a2358'
    'ec495f542e163bfda920aef2fa62af0cc81b05d7c4da7bb75a55543bb","summary":"one se'
    "quence and head per group; K and V in one run of rows, chunks of 32; online "
    'softmax in each SIMD group, then one merge","threadgroup_bytes":2368,"varian'
    't":"c1"},{"barriers":2,"block":8,"buffers":["o","q","k","v","tables","table_'
    'starts","lengths"],"group_size":256,"head_dim":128,"limits":{"max_threads_pe'
    'r_threadgroup":1024,"static_threadgroup_memory_bytes":4672,"thread_execution'
    '_width":32},"name":"paged_p1_b8_d128","source_sha256":"e12e1de5c9ffc1f096717'
    '3dd404d2ddfc75cfcdde4de099639bc6e81ed935000","summary":"one sequence and hea'
    "d per group; K and V through the block table in blocks of 8; online softmax "
    'in each SIMD group, then one merge","threadgroup_bytes":4672,"variant":"p1"}'
    ',{"barriers":2,"block":16,"buffers":["o","q","k","v","tables","table_starts"'
    ',"lengths"],"group_size":256,"head_dim":128,"limits":{"max_threads_per_threa'
    'dgroup":1024,"static_threadgroup_memory_bytes":4672,"thread_execution_width"'
    ':32},"name":"paged_p1_b16_d128","source_sha256":"71acaf31389d5c29e8fbc8e2c2a'
    '67af30f7639563f2298d76e9eb2a187f0dcac","summary":"one sequence and head per '
    "group; K and V through the block table in blocks of 16; online softmax in ea"
    'ch SIMD group, then one merge","threadgroup_bytes":4672,"variant":"p1"},{"ba'
    'rriers":2,"block":32,"buffers":["o","q","k","v","tables","table_starts","len'
    'gths"],"group_size":256,"head_dim":128,"limits":{"max_threads_per_threadgrou'
    'p":1024,"static_threadgroup_memory_bytes":4672,"thread_execution_width":32},'
    '"name":"paged_p1_b32_d128","source_sha256":"38eee8d553738974aa2c6613ac6d10b7'
    'd16e70f8bd55ac4bb18f2c04a6b7265d","summary":"one sequence and head per group'
    "; K and V through the block table in blocks of 32; online softmax in each SI"
    'MD group, then one merge","threadgroup_bytes":4672,"variant":"p1"},{"barrier'
    's":2,"block":null,"buffers":["o","q","k","v","bases","lengths"],"group_size"'
    ':256,"head_dim":128,"limits":{"max_threads_per_threadgroup":1024,"static_thr'
    'eadgroup_memory_bytes":4672,"thread_execution_width":32},"name":"paged_c1_d1'
    '28","source_sha256":"43387fa165de03cb5eb2f6db67e2d4b1808592290a4d1ecd00b048a'
    '9a34f2560","summary":"one sequence and head per group; K and V in one run of'
    ' rows, chunks of 32; online softmax in each SIMD group, then one merge","thr'
    'eadgroup_bytes":4672,"variant":"c1"},{"barriers":0,"block":null,"buffers":["'
    'y","x"],"group_size":256,"head_dim":null,"limits":{"max_threads_per_threadgr'
    'oup":1024,"static_threadgroup_memory_bytes":0,"thread_execution_width":32},"'
    'name":"paged_probe_exp","source_sha256":"f275fe9b770a92fc7f7a25e8b47c162b70b'
    'aff52496ec38d87ff4898cd0788f0","summary":"precise::exp at each argument","th'
    'readgroup_bytes":0,"variant":null}],"library_sha256":"ef9ed368241d04dc6b6ee5'
    '1c70420146decda2ad37ea5fea8c5fe4bb9699d351"},"speedup":{"bandwidth_gb_per_se'
    'cond":105.367976134401,"fraction_rule":"effective GB/s of a side / the bandw'
    "idth ceiling, and modeled GB/s / the bandwidth ceiling; the ceiling comes fr"
    'om one separate Day 74 run on this host","hypotheses":[{"batches":[1,8,32],"'
    'held_at":[0,1],"missed_at":[],"predicted":["no_clear_difference"],"step":"p1'
    '_b32_over_c1"},{"batches":[1,8,32],"held_at":[0,1],"missed_at":[],"predicted'
    '":["no_clear_difference","slower"],"step":"p1_b16_over_c1"},{"batches":[1],"'
    'held_at":[0],"missed_at":[],"predicted":["slower"],"step":"p1_b8_over_p1_b32'
    '_at_batch_1"},{"batches":[32],"held_at":[],"missed_at":[],"predicted":["no_c'
    'lear_difference"],"step":"p1_b8_over_p1_b32_at_batch_32"},{"batches":[1,8,32'
    '],"held_at":[],"missed_at":[0,1],"predicted":["slower"],"step":"c1_over_torc'
    'h"}],"hypothesis_rule":"a prediction holds at a point of a batch size that t'
    "he step names when the verdict of the first side over its base is one of the"
    " verdicts that the step predicted; a step makes no prediction at any other b"
    'atch size","min_faster_ratio":1.1,"points":[{"batch":1,"context":128,"head_d'
    'im":64,"index":0,"rates":{"c1":{"effective_fraction_of_bandwidth":0.04313681'
    '325604839,"effective_gb_per_second":4.545238709677419,"iqr_effective_gb_per_'
    'second":[2.7218750804893754,5.517160727151225],"iqr_ns_per_call":98354.0,"me'
    'dian_ns_per_call":116250.0,"modeled_fraction_of_bandwidth":0.043142038160754'
    '79,"modeled_gb_per_second":4.545789247311828},"p1_b16":{"effective_fraction_'
    'of_bandwidth":0.029304044067293648,"effective_gb_per_second":3.0877078159240'
    '323,"iqr_effective_gb_per_second":[3.053139761646804,4.545238709677419],"iqr'
    '_ns_per_call":56812.5,"median_ns_per_call":171125.0,"modeled_fraction_of_ban'
    'dwidth":0.02932179118700494,"modeled_gb_per_second":3.0895777940102263},"p1_'
    'b32":{"effective_fraction_of_bandwidth":0.044238884741743784,"effective_gb_p'
    'er_second":4.661361751680576,"iqr_effective_gb_per_second":[3.22594510110383'
    '9,5.558280078895463],"iqr_ns_per_call":68729.5,"median_ns_per_call":113354.0'
    ',"modeled_fraction_of_bandwidth":0.0442549599178854,"modeled_gb_per_second":'
    '4.663055560456622},"p1_b8":{"effective_fraction_of_bandwidth":0.020655904292'
    '586943,"effective_gb_per_second":2.1764708305357723,"iqr_effective_gb_per_se'
    'cond":[1.5268455842513997,2.7791400394477317],"iqr_ns_per_call":155937.5,"me'
    'dian_ns_per_call":242771.0,"modeled_fraction_of_bandwidth":0.020678421630115'
    '202,"modeled_gb_per_second":2.17884343681906},"torch_sdpa":{"effective_fract'
    'ion_of_bandwidth":0.023633128912002945,"effective_gb_per_second":2.490174963'
    '1811487,"iqr_effective_gb_per_second":[2.084009749863928,3.4497248101745153]'
    ',"iqr_ns_per_call":100375.0,"median_ns_per_call":212187.5,"modeled_fraction_'
    'of_bandwidth":null,"modeled_gb_per_second":null}},"steps":[{"first":"p1_b32"'
    ',"held":true,"iqr_separated":false,"predicted":["no_clear_difference"],"rati'
    'o":1.025548282372038,"second":"c1","step":"p1_b32_over_c1","verdict":"no_cle'
    'ar_difference"},{"first":"p1_b16","held":true,"iqr_separated":false,"predict'
    'ed":["no_clear_difference","slower"],"ratio":0.6793279766252739,"second":"c1'
    '","step":"p1_b16_over_c1","verdict":"no_clear_difference"},{"first":"p1_b8",'
    '"held":true,"iqr_separated":true,"predicted":["slower"],"ratio":0.4669173830'
    '482224,"second":"p1_b32","step":"p1_b8_over_p1_b32_at_batch_1","verdict":"sl'
    'ower"},{"first":"c1","held":false,"iqr_separated":false,"predicted":["slower'
    '"],"ratio":1.825268817204301,"second":"torch_sdpa","step":"c1_over_torch","v'
    'erdict":"no_clear_difference"}]},{"batch":8,"context":64,"head_dim":128,"ind'
    'ex":1,"rates":{"c1":{"effective_fraction_of_bandwidth":0.2103357958890889,"e'
    'ffective_gb_per_second":22.162657121451762,"iqr_effective_gb_per_second":[8.'
    '874666666666666,24.51128079129529],"iqr_ns_per_call":306209.0,"median_ns_per'
    '_call":192208.0,"modeled_fraction_of_bandwidth":0.21036107663378711,"modeled'
    '_gb_per_second":22.16532090235578},"p1_b16":{"effective_fraction_of_bandwidt'
    'h":0.21533008072569906,"effective_gb_per_second":22.6888948069241,"iqr_effec'
    'tive_gb_per_second":[22.42021052631579,23.336346355065437],"iqr_ns_per_call"'
    ':7459.0,"median_ns_per_call":187750.0,"modeled_fraction_of_bandwidth":0.2154'
    '0772378365303,"modeled_gb_per_second":22.697075898801597},"p1_b32":{"effecti'
    've_fraction_of_bandwidth":0.20799085610932477,"effective_gb_per_second":21.9'
    '15575562700965,"iqr_effective_gb_per_second":[19.362909090909092,22.34670163'
    '934426],"iqr_ns_per_call":29375.0,"median_ns_per_call":194375.0,"modeled_fra'
    'ction_of_bandwidth":0.20804085391127414,"modeled_gb_per_second":21.920843729'
    '903538},"p1_b8":{"effective_fraction_of_bandwidth":0.2356753602980611,"effec'
    'tive_gb_per_second":24.83263573935246,"iqr_effective_gb_per_second":[21.6281'
    '64380223193,24.905373565402446],"iqr_ns_per_call":25917.0,"median_ns_per_cal'
    'l":171542.0,"modeled_fraction_of_bandwidth":0.2358169921251633,"modeled_gb_p'
    'er_second":24.847559198330437},"torch_sdpa":{"effective_fraction_of_bandwidt'
    'h":0.17670295576877687,"effective_gb_per_second":18.6188328263226,"iqr_effec'
    'tive_gb_per_second":[17.743197144320924,18.897682507009264],"iqr_ns_per_call'
    '":14667.0,"median_ns_per_call":228792.0,"modeled_fraction_of_bandwidth":null'
    ',"modeled_gb_per_second":null}},"steps":[{"first":"p1_b32","held":true,"iqr_'
    'separated":false,"predicted":["no_clear_difference"],"ratio":0.9888514469453'
    '377,"second":"c1","step":"p1_b32_over_c1","verdict":"no_clear_difference"},{'
    '"first":"p1_b16","held":true,"iqr_separated":false,"predicted":["no_clear_di'
    'fference","slower"],"ratio":1.0237443408788283,"second":"c1","step":"p1_b16_'
    'over_c1","verdict":"no_clear_difference"},{"first":"c1","held":false,"iqr_se'
    'parated":false,"predicted":["slower"],"ratio":1.1903354699076,"second":"torc'
    'h_sdpa","step":"c1_over_torch","verdict":"no_clear_difference"}]}],"ratio_ru'
    'le":"ratio = median sample time of the second side / median sample time of t'
    "he first side, from the same point of the same run with the same calls per s"
    "ample; faster when ratio >= min_faster_ratio and the first side's p75 sample"
    " time is below the second side's p25; slower when 1 / ratio >= min_faster_ra"
    "tio and the second side's p75 is below the first side's p25; otherwise no_cl"
    'ear_difference","vendor":"torch.nn.functional.scaled_dot_product_attention(q'
    ", k, v, scale=s) on views of the device rows: q of shape B x 8 x 1 x D, and "
    "k and v of shape B x 8 x L x D over the contiguous cache, with s the float32"
    ' scale of the head dimension, on the MPS device, PyTorch 2.15.0"},"summary":'
    '{"bandwidth_gb_per_second":105.367976134401,"benchmark_points":2,"correctnes'
    's_cases":2,"hypotheses":{"c1_over_torch":{"held":0,"missed":2},"p1_b16_over_'
    'c1":{"held":2,"missed":0},"p1_b32_over_c1":{"held":2,"missed":0},"p1_b8_over'
    '_p1_b32_at_batch_1":{"held":1,"missed":0},"p1_b8_over_p1_b32_at_batch_32":{"'
    'held":0,"missed":0}},"identical_repeats":{"c1":true,"p1_b16":true,"p1_b32":t'
    'rue,"p1_b8":true},"label":"host-specific Apple GPU (Metal) measurement","loa'
    'd_average_after":[10.4892578125,13.578125,13.7978515625],"load_average_befor'
    'e":[10.4892578125,13.578125,13.7978515625],"max_bound_ratio":{"c1":0.0034224'
    '127859317946,"p1_b16":0.00188098348748613,"p1_b32":0.0034224127859317946,"p1'
    '_b8":0.0013490932643821353},"memory":{"allocated_current_bytes":{"c1":162252'
    '8,"p1_b16":738048,"p1_b32":934656,"p1_b8":705280,"torch_sdpa":1614336},"kv_b'
    'ytes":{"c1":1605632,"p1_b16":720896,"p1_b32":917504,"p1_b8":688128,"torch_sd'
    'pa":1605632},"kv_over_contiguous":{"p1_b16":0.4489795918367347,"p1_b32":0.57'
    '14285714285714,"p1_b8":0.42857142857142855},"tokens":152},"points":[{"batch"'
    ':1,"context":128,"effective_gb_per_second":{"c1":4.545238709677419,"p1_b16":'
    '3.0877078159240323,"p1_b32":4.661361751680576,"p1_b8":2.1764708305357723,"to'
    'rch_sdpa":2.4901749631811487},"head_dim":64,"index":0,"median_us_per_call":{'
    '"c1":116.25,"p1_b16":171.125,"p1_b32":113.354,"p1_b8":242.771,"torch_sdpa":2'
    '12.1875},"verdicts":{"c1_over_torch":"no_clear_difference","p1_b16_over_c1":'
    '"no_clear_difference","p1_b32_over_c1":"no_clear_difference","p1_b8_over_p1_'
    'b32_at_batch_1":"slower"}},{"batch":8,"context":64,"effective_gb_per_second"'
    ':{"c1":22.162657121451762,"p1_b16":22.6888948069241,"p1_b32":21.915575562700'
    '965,"p1_b8":24.83263573935246,"torch_sdpa":18.6188328263226},"head_dim":128,'
    '"index":1,"median_us_per_call":{"c1":192.208,"p1_b16":187.75,"p1_b32":194.37'
    '5,"p1_b8":171.542,"torch_sdpa":228.792},"verdicts":{"c1_over_torch":"no_clea'
    'r_difference","p1_b16_over_c1":"no_clear_difference","p1_b32_over_c1":"no_cl'
    'ear_difference"}}],"probe_max_ulps":1.4061690587550402,"sentinel_rows":27408'
    ',"timed_samples":50,"unscaled_exp_overflow_cases":[0],"warnings":0},"timer":'
    '"time.perf_counter_ns","torch_mps_switches":{"source":"os.environ, read befo'
    "re the runtime imports torch; null means unset, and a value that is not a sh"
    'ort token is \'unknown\'","values":{"PYTORCH_MPS_FAST_MATH":null,"PYTORCH_MPS_'
    'PREFER_METAL":null}},"verification":{"gpu_only":["the samples_ns of each sid'
    'e: checked for form only, never observed again","each kernel output digest, '
    "max_abs_error and differing count, unless every value equals the rounded ref"
    'erence: max_bound_ratio is checked to be at most 1, not recomputed","identic'
    'al_repeats: the CPU cannot rerun the GPU","the exp probe results digest and '
    'measured error: checked against the rule","the pipeline limits: checked for '
    'form, then used to rebuild the admissions","every allocator reading and poll'
    ' count: checked for form only","the checks of the timing points and of the m'
    'emory mix: checked against their bounds, not recomputed","the warnings, the '
    'MPS switches and the load averages: checked for form only","the elapsed_ns o'
    "f the run: checked to cover the timed samples within the budget, not recompu"
    'ted","the ceiling: its report digest, config digest, rate, kernel, buffer an'
    "d load averages are checked for form, and a measurement needs a measured cei"
    "ling from the same environment; only a verify that gets the ceiling report c"
    'hecks them against that report"],"recomputed":["the config, its digest and t'
    'he planned work","the declared plan, every kernel digest and the library dig'
    'est","every input digest, block table digest, reference digest and bound dig'
    'est, from the seed","each layout, launch and sentinel row count, and each ad'
    'mission from the recorded limits","the exp probe arguments and the declared '
    'probe assumption","each sample statistic, GB/s rate, model byte count, ratio'
    ', verdict, ceiling fraction and held hypothesis, from the raw samples","the '
    "lengths of the memory mix, the bytes of each side by construction, the token"
    ' shares and each memory difference and ratio, from the recorded readings","t'
    'he budget and the timed total of the run, the summary and the SHA-256 seal"]'
    '},"warnings":{"capture":"warnings.catch_warnings(record=True) with simplefil'
    "ter('always'), from before the runtime imports torch to the end of the run; "
    'equal warnings are kept once with a count","count":0,"distinct":0,"records":'
    '[],"torch_imported_before_capture":false}}'
)


def recorded():
    return json.loads(RECORDED_REPORT_JSON)


def test_the_recorded_report_verifies_as_a_measurement_on_any_host():
    config = config_from_mapping(RECORDED_CONFIG)

    summary = verify_report(recorded(), config=config)

    assert canonical_json_bytes(recorded()).decode("ascii") == RECORDED_REPORT_JSON
    assert summary["measured"] is True
    assert summary["scope"] == "apple_gpu_metal_this_host"
    assert summary["label"] == "host-specific Apple GPU (Metal) measurement"
    assert summary["config_sha256"] == config.fingerprint()
    assert summary["ceiling_report_sha256"] == CEILING_SHA256
    assert summary["load_average_before"] == [
        10.4892578125,
        13.578125,
        13.7978515625,
    ]
    assert (summary["correctness_cases"], summary["benchmark_points"]) == (2, 2)


def test_the_recorded_report_verifies_where_libm_rounds_otherwise(monkeypatch):
    real_exp, real_log = numpy.exp, numpy.log

    def nudge(function):
        def other(values, *args, **kwargs):
            result = function(values, *args, **kwargs)
            if isinstance(result, numpy.ndarray) and result.dtype == numpy.float64:
                up = numpy.nextafter(result, numpy.inf)
                result = numpy.where(result.view(numpy.int64) % 3 == 0, up, result)
            return result

        return other

    monkeypatch.setattr(numpy, "exp", nudge(real_exp))
    monkeypatch.setattr(numpy, "log", nudge(real_log))
    assert verify_report(recorded())["measured"] is True


def test_the_report_seals_the_plan_that_was_declared_before_the_run():
    report = recorded()

    assert report["plan"] == {**plan_mapping(), "sha256": plan_sha256()}
    assert report["config"]["plan_sha256"] == plan_sha256()
    assert report["plan"]["declared"] == [dict(entry) for entry in DECLARED]
    assert report["ceiling"]["environment"] == report["environment"]
    assert report["ceiling"]["report_sha256"] == CEILING_SHA256


def test_the_fresh_process_captured_the_warnings_from_before_the_torch_import():
    report = recorded()

    assert report["warnings"]["torch_imported_before_capture"] is False
    assert report["warnings"]["count"] == 0
    assert report["torch_mps_switches"]["values"] == {
        "PYTORCH_MPS_FAST_MATH": None,
        "PYTORCH_MPS_PREFER_METAL": None,
    }


def test_the_apple_gpu_kept_its_bounds_bits_sentinels_and_probe_assumption():
    report = recorded()
    summary = report["summary"]

    assert summary["identical_repeats"] == dict.fromkeys(
        ("p1_b8", "p1_b16", "p1_b32", "c1"), True
    )
    assert max(summary["max_bound_ratio"].values()) <= 1
    assert summary["unscaled_exp_overflow_cases"] == [0]
    assert summary["sentinel_rows"] > 0
    assert report["exp_probe"]["holds"] is True
    for case in report["correctness"]["cases"]:
        assert case["placements"]["8"]["free_blocks"] == case["case"]["free_blocks"]
    for entry in report["shaders"]["kernels"]:
        assert entry["limits"]["thread_execution_width"] == 32
        assert entry["limits"]["static_threadgroup_memory_bytes"] == (
            KERNELS[entry["name"]].threadgroup_bytes
        )


def test_the_memory_record_sets_each_reading_beside_the_design():
    mix = recorded()["memory"]["mix"]
    sides = mix["sides"]

    assert set(sides) == set(SIDES)
    for side in ("p1_b8", "p1_b16", "p1_b32"):
        kv = sides[side]["construction_bytes"]["kv"]
        assert kv < sides["c1"]["construction_bytes"]["kv"]
        assert mix["kv_over_contiguous"][side] < 1
    for entry in sides.values():
        assert entry["readings"]["polls"] >= 1
        assert entry["allocated_current_bytes"] >= entry["construction_bytes"]["kv"]


@pytest.mark.parametrize(
    "path",
    [
        ("summary", "points", 0, "verdicts", "p1_b32_over_c1"),
        ("speedup", "points", 1, "steps", 0, "held"),
        ("memory", "mix", "sides", "c1", "readings", "polls"),
        ("environment", "macos_version"),
    ],
)
def test_a_recorded_field_changed_and_resealed_is_rejected(path):
    report = copy.deepcopy(recorded())
    target = report
    for key in path[:-1]:
        target = target[key]
    value = target[path[-1]]
    if isinstance(value, str):
        target[path[-1]] = "27.3" if value[0].isdigit() else "faster"
    elif isinstance(value, bool):
        target[path[-1]] = not value
    else:
        target[path[-1]] = 0
    report.pop("report_sha256")

    with pytest.raises(MetalPagedVerificationError):
        verify_report(seal_report(report))


def test_the_command_verifies_the_recorded_file_without_torch(tmp_path, capsys):
    path = tmp_path / "recorded.json"
    path.write_text(RECORDED_REPORT_JSON + "\n", encoding="ascii")

    assert main(["verify", "--report", str(path)]) == EXIT_OK
    expected = capsys.readouterr().out
    assert expected.startswith(
        f"verified_metal_paged_measurement={recorded()['report_sha256']} "
    )
    script = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "from ai_journey.metal_paged_cli import main\n"
        "sys.exit(main(sys.argv[1:]))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, "verify", "--report", str(path)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    assert completed.returncode == EXIT_OK, completed.stderr
    assert completed.stdout == expected
    path.write_text(RECORDED_REPORT_JSON.replace('"polls":', '"polls": ') + "\n")
    assert main(["verify", "--report", str(path)]) == EXIT_REJECTED


@requires_metal
def test_this_gpu_reports_the_recorded_pipeline_limits():
    runtime = paged_runtime()

    for entry in recorded()["shaders"]["kernels"]:
        assert runtime.limits[entry["name"]].to_mapping() == entry["limits"]
