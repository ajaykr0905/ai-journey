"""One real Day 88 report from the development host, verified on any host.

``RECORDED_REPORT_JSON`` is the canonical file that ``spec_decode_cli run``
wrote on 2026-12-05 at 17:37 IST under the shared timing lock, with the
code of the commit that pins it, on the CPU and on the Apple GPU through
MPS. The ``uptime`` command printed load averages of 3.51, 3.29 and 3.10
before the run and 3.39, 3.27 and 3.09 after it, from other jobs. The run
is short: the two pinned models, the first 4 prompts of the pinned mix
with outputs of 12 to 20 tokens, k = 2 and 4, and one warmup and three
timed passes of each side. So it describes that moment only. The report is
here to be verified, by a host without torch or MPS too: the verifier needs
no model and no device.
"""

import copy
import json

import pytest

from ai_journey.memory_access_plan import canonical_json_bytes
from ai_journey.memory_access_report import DIGEST_FIELD, seal_report
from ai_journey.spec_decode_cli import EXIT_OK, EXIT_REJECTED, main
from ai_journey.spec_decode_config import parse_config
from ai_journey.spec_decode_verify import SpecDecodeVerificationError, verify_report
from test_spec_decode_config import pinned_mapping

RECORDED_SHA256 = "9af977348a2539490e2cf2ea141d30c02e3df217e89c0bc8f3f7c5bd3763d93f"
RECORDED_LOAD_BEFORE = [3.51171875, 3.2939453125, 3.1005859375]
RECORDED_LOAD_AFTER = [3.390625, 3.2724609375, 3.09375]


def recorded_config():
    """The pinned config with the changes of the recorded run, and no others."""

    data = pinned_mapping()
    data["name"] = "day-88-spec-decode-recorded"
    data["requests"].update(count=4, min_output_tokens=12, max_output_tokens=20)
    data["load"].update(
        draft_tokens=[2, 4], repeats=3, warmup=1, max_runtime_seconds=120
    )
    return parse_config(data)


# The canonical report of that run, byte for byte, without its final newline.
RECORDED_REPORT_JSON = (
    '{"checks":{"checked_passes":40,"mismatched_passes":0,"timed_passes":30,"warm'
    'up_passes":10},"config":{"draft":{"block_size":128,"embedding_dim":64,"feed_'
    'forward_expansion":4,"head_count":2,"layer_count":1,"seed":1088,"vocab_size"'
    ':512},"load":{"cpu_threads":1,"devices":["cpu","mps"],"draft_tokens":[2,4],"'
    'max_runtime_seconds":120,"repeats":3,"warmup":1},"name":"day-88-spec-decode-'
    'recorded","ngram":{"prompt_lookup_max":3,"prompt_lookup_min":1},"requests":{'
    '"count":4,"max_output_tokens":20,"max_prompt_tokens":48,"max_unit_tokens":6,'
    '"min_output_tokens":12,"min_prompt_tokens":24,"min_unit_tokens":2,"seed":88}'
    ',"schema_version":1,"statement":"Greedy speculative decoding on the KV-cache'
    " decode loop of this repository, one request at a time. A seeded, untrained "
    "target decoder runs plain and with two drafters: a smaller seeded, untrained"
    " draft decoder and prompt lookup over n-grams. It runs on the CPU, and on th"
    "e Apple GPU through MPS when torch reports MPS. Every time is a measurement "
    'of the host that runs it. No vLLM, CUDA, NVIDIA GPU or cloud instance runs."'
    ',"target":{"block_size":128,"embedding_dim":256,"feed_forward_expansion":4,"'
    'head_count":8,"layer_count":4,"seed":88,"vocab_size":512}},"config_sha256":"'
    'ab077b388ab33fe6c60ffb9e6fd6c6a7132f4edc4e03b8878f79c3871eb62fbc","devices":'
    '{"cpu_threads":1,"run":["cpu","mps"],"skipped":{}},"environment":{"cpu_count'
    '":11,"numpy_version":"1.26.4","platform_machine":"arm64","platform_system":"'
    'Darwin","python_implementation":"CPython","python_version":"3.11.14","torch_'
    'version":"2.15.0"},"evidence_boundary":{"cloud_instance_used":false,"cuda_us'
    'ed":false,"host_specific":true,"http_server_used":false,"local_engine_this_h'
    'ost":true,"nvidia_gpu_used":false,"portable_performance_claim":false,"produc'
    'tion_claim":false,"statement":"These are wall-clock times of the speculative'
    " decode loop of this repository, in one Python process on the host that made"
    " this report, at the recorded load averages. The target and the draft model "
    "are seeded, untrained decoders, so their tokens are not text. The draft mode"
    "l learned nothing from the target, so a draft passes only by chance. No vLLM"
    ', HTTP server, tokenizer, CUDA, NVIDIA GPU or cloud instance ran.","tokenize'
    'r_used":false,"trained_model":false,"vllm_used":false},"host_load":{"after":'
    '[3.390625,3.2724609375,3.09375],"before":[3.51171875,3.2939453125,3.10058593'
    '75],"source":"os.getloadavg(): the 1, 5 and 15 minute load averages that upt'
    "ime prints, read before and after the run and before and after each timed pa"
    'ss"},"kind":"speculative_decoding_measurement","label":"host-specific in-pro'
    'cess speculative decoding measurement","lookup_sources":[{"distinct":{"outpu'
    't":{"accepted_tokens":2,"drafted_tokens":7,"verify_steps":5},"prompt":{"acce'
    'pted_tokens":0,"drafted_tokens":0,"verify_steps":0}},"draft_tokens":2,"repet'
    'itive":{"output":{"accepted_tokens":5,"drafted_tokens":22,"verify_steps":13}'
    ',"prompt":{"accepted_tokens":0,"drafted_tokens":0,"verify_steps":0}}},{"dist'
    'inct":{"output":{"accepted_tokens":2,"drafted_tokens":8,"verify_steps":5},"p'
    'rompt":{"accepted_tokens":0,"drafted_tokens":0,"verify_steps":0}},"draft_tok'
    'ens":4,"repetitive":{"output":{"accepted_tokens":5,"drafted_tokens":32,"veri'
    'fy_steps":13},"prompt":{"accepted_tokens":0,"drafted_tokens":0,"verify_steps'
    '":0}}}],"measured":true,"measurement_scope":"local_engine_this_host","method'
    '":{"acceptance":"a step with d >= 1 drafts is a verify step, a step with d ='
    " 0 a plain step; acceptance_rate = accepted / drafted tokens; accepted_per_v"
    "erify_step = accepted / verify steps; mean_acceptance_length = 1 + accepted "
    "/ verify steps; tokens_per_step = output tokens after the first / steps; his"
    "togram[j] counts the verify steps that accepted j drafts; lookup_hit_share ="
    ' verify steps / steps","check":"after the clock stops, every warmup and time'
    "d pass must return each output equal to the reference token for token, and e"
    "very pass of a side must repeat the acceptance trace of its first pass; the "
    "target and the draft weights must keep their SHA-256 (transformer_lab.model_"
    'fingerprint) on every device","draft_model":"spec_decode_engine.ModelDrafter'
    ": a seeded, untrained, smaller decoder in its own slot; it prefills the prom"
    "pt with the target; a proposal runs the context tokens after its valid lengt"
    "h in one extend pass, then one-token passes, and returns exactly d greedy dr"
    'afts","engine":"spec_decode_engine.VerifyEngine: one Day 87 SlotEngine slot '
    "of slot_tokens keys and values in each layer; a prefill runs the prompt; an "
    "extend pass runs m tokens of one sequence at their positions, writes their k"
    "eys and values and masks every key after each query; the next token is the a"
    'rgmax; requests run one after another","load":"os.getloadavg(): the 1, 5 and'
    " 15 minute load averages that uptime prints, read before and after the run a"
    'nd before and after each timed pass","lookup":"for each k, the n-gram drafte'
    "r runs again over the reference outputs; a verify step drafts from the promp"
    "t when its first draft token lies in the prompt, else from the output; each "
    "request kind and source counts its verify steps, drafted tokens and accepted"
    ' tokens","margin":"the smallest lead of a reference token over the largest o'
    "ther logit, from one full forward pass of the CPU model over each prompt and"
    " output; the run stops before its first pass when the lead is not above zero"
    "; a run returns another token only after a numeric change larger than the le"
    'ad","metrics":"for a request with n output tokens: ttft_ns runs from its sta'
    "rt to its first token on the host; draft_ns and verify_ns sum the draft and "
    "verify phases of its steps; e2e_ns = ttft_ns + draft_ns + verify_ns; tpot_ns"
    " = (draft_ns + verify_ns) // (n - 1); the decode_ns and e2e_ns of a pass sum"
    ' those of its requests; each side pools every request of its timed passes","'
    "mix\":\"value = low + (the first 8 bytes of SHA-256(f'{seed}:{index}:{field}')"
    ", a big-endian integer) mod (high - low + 1); request i is repetitive when i"
    " is even, else distinct; fields prompt_tokens, output_tokens, unit_tokens (r"
    "epetitive only) and token-{position}; a token-{position} draw in [0, free - "
    "1] picks from the still free vocabulary ids in increasing order; a repetitiv"
    "e prompt repeats its unit of unit_tokens distinct ids up to prompt_tokens; a"
    ' distinct prompt draws prompt_tokens distinct ids","model":"for each draft-m'
    "odel side: p = accepted / drafted tokens; iid_tokens_per_step = inference_sp"
    "eculative.SpeculativePlan(k, p).expected_output_tokens_per_target_pass, or 1"
    " when p = 0; draft_cost_per_token = draft_ns of the median pass / drafted to"
    "kens / plain_step_ns of the median plain pass; textbook_speedup = iid_tokens"
    "_per_step / (1 + k * draft_cost_per_token), which assumes that a verify pass"
    " costs one plain step; break_even_acceptance = the smallest i / 1000 whose i"
    'id_tokens_per_step reaches the measured step_cost, or null","ngram":"a port '
    "of _find_longest_matched_ngram_and_propose_tokens in vllm/v1/spec_decode/ngr"
    "am_proposer.py at vLLM commit 155488d853a0bc42df227dbfc74005b3fd488e94: over"
    " the prompt and the accepted output, find the longest suffix of prompt_looku"
    "p_min to prompt_lookup_max tokens that also occurs earlier and ends before t"
    "he last token, keep its earliest occurrence, and propose the at most k token"
    's that follow it, never past the context end or max_model_len","reference":"'
    "transformer_cache.generate_cached(model, prompt, new_tokens=n, top_k=1, seed"
    "=0) on the CPU, one request at a time: plain greedy decoding of the target; "
    "every warmup and timed pass of every side must return each output equal to i"
    't token for token","rollback":"after a step, the target slot keeps the keys '
    "and values of the context and the accepted drafts, and the draft slot keeps "
    "those that the draft model ran; the rollback moves the valid length only; th"
    "e next pass writes over the stale rows before any query can see them, and th"
    'e mask hides them until then","rotation":"each side runs its warmup passes f'
    "irst, untimed, in side order; then repeat r visits the sides in side order s"
    'hifted by r: side (r + k) mod S for k = 0 .. S - 1","speedup":"the median pa'
    "ss of a side is the pass at nearest rank 50 when its passes are sorted by de"
    "code_ns, then by repeat; plain_step_ns = decode_ns of the median plain pass "
    "/ plain steps; draft_cost and verify_cost = draft_ns and verify_ns of the me"
    "dian pass of the side / (steps * plain_step_ns); step_cost = draft_cost + ve"
    "rify_cost; speedup = tokens_per_step / step_cost, which equals the median pl"
    "ain decode_ns over the median decode_ns of the side on the same device; e2e_"
    "speedup = the median pass sum of e2e_ns of the plain side / that of the side"
    '","statistics":"nearest rank: sorted samples[ceil(p * n / 100) - 1] for p in'
    ' 25, 50, 75 and 90; median is p50 and IQR is p75 - p25; no interpolation","s'
    'tep":"a step drafts d = min(k, r - 1) tokens or fewer, r the tokens the requ'
    "est still needs; the n-gram drafter uses max_model_len = slot_tokens and the"
    " prompt_lookup_min and prompt_lookup_max of the config; one extend pass of t"
    "he target runs the last accepted token and the d drafts; the longest prefix "
    "of drafts equal to the target argmax is accepted, then the target token afte"
    "r it; Tensor.tolist() copies the drafts and the target tokens to host memory"
    ", which waits for the device; the clock reads time.perf_counter_ns() at the "
    "request start, after its first token, after each draft phase and after each "
    'verify phase"},"mix":{"kinds":{"distinct":2,"repetitive":2},"mix_sha256":"2b'
    '5f905a0f4aece06352709913fce9d653c23682f03974b497b5c2e76fb325ee","output_toke'
    'ns":63,"prompt_tokens":159,"requests":4},"model":{"boundary":"An analytical '
    "model with measured inputs. It assumes k drafts in every step and an indepen"
    "dent acceptance at the measured rate. No clock or device measured these numb"
    'ers.","rows":[{"acceptance_rate":0.0,"break_even_acceptance":0.886,"draft_co'
    'st_per_token":0.24377154035837167,"draft_tokens":2,"iid_tokens_per_step":1.0'
    ',"measured_speedup":0.3744199136266845,"measured_step_cost":2.67079811624829'
    '94,"measured_tokens_per_step":1.0,"side":"cpu-draft-model-k2","textbook_spee'
    'dup":0.6722494379915166},{"acceptance_rate":0.0,"break_even_acceptance":0.72'
    '2,"draft_cost_per_token":0.22383726718636018,"draft_tokens":4,"iid_tokens_pe'
    'r_step":1.0,"measured_speedup":0.346382253295976,"measured_step_cost":2.8869'
    '839331679676,"measured_tokens_per_step":1.0,"side":"cpu-draft-model-k4","tex'
    'tbook_speedup":0.5276072975105924},{"acceptance_rate":0.0,"break_even_accept'
    'ance":0.567,"draft_cost_per_token":0.35791833206981066,"draft_tokens":2,"iid'
    '_tokens_per_step":1.0,"measured_speedup":0.529619463326545,"measured_step_co'
    'st":1.8881481313375275,"measured_tokens_per_step":1.0,"side":"mps-draft-mode'
    'l-k2","textbook_speedup":0.5828060566018001},{"acceptance_rate":0.0,"break_e'
    'ven_acceptance":0.651,"draft_cost_per_token":0.2631474281754708,"draft_token'
    's":4,"iid_tokens_per_step":1.0,"measured_speedup":0.39583776223776224,"measu'
    'red_step_cost":2.526287523319577,"measured_tokens_per_step":1.0,"side":"mps-'
    'draft-model-k4","textbook_speedup":0.4871894240781666}]},"models":{"draft":{'
    '"dtype":"float32","model_sha256":"309175e9c5f5c3d3e27e8192d8bbdf4266cf1c3e8d'
    '3073acc00f538b832ef078","parameter_count":123840},"target":{"dtype":"float32'
    '","model_sha256":"da91762c1006857f15b3d6d9c29884632a442254e46708636ad15b8fc7'
    '756fda","parameter_count":3454464}},"percentile_method":"nearest rank: sorte'
    "d samples[ceil(p * n / 100) - 1] for p in 25, 50, 75 and 90; median is p50 a"
    'nd IQR is p75 - p25; no interpolation","reference":{"min_lead":0.00101411342'
    '6208496,"outputs":[[11,179,301,179,67,4,67,295,53,4,375,322,4,375,322,53,375'
    ",375],[259,449,186,125,125,125,125,389,125,75,201,129],[322,141,101,322,141,"
    "429,59,59,59,59,59,322,125,59,59,322,141,429,375],[352,413,486,264,322,174,2"
    '64,322,361,283,261,264,422,332]],"outputs_sha256":"1b2fe0cad5b568810e474cf66'
    'ff6643c990744b0a775a0a037a0b9196ceb9137"},"report_sha256":"9af977348a2539490'
    'e2cf2ea141d30c02e3df217e89c0bc8f3f7c5bd3763d93f","run":{"elapsed_ns":4384464'
    '500,"max_runtime_ns":120000000000},"runner":"spec_decode_bench.run_bench","s'
    'chema_version":1,"sides":[{"acceptance":{"all":{"acceptance_rate":null,"acce'
    'pted_per_verify_step":null,"accepted_tokens":0,"drafted_tokens":0,"histogram'
    '":[0],"lookup_hit_share":0.0,"mean_acceptance_length":null,"steps":59,"token'
    's_per_step":1.0,"verify_steps":0},"distinct":{"acceptance_rate":null,"accept'
    'ed_per_verify_step":null,"accepted_tokens":0,"drafted_tokens":0,"histogram":'
    '[0],"lookup_hit_share":0.0,"mean_acceptance_length":null,"steps":24,"tokens_'
    'per_step":1.0,"verify_steps":0},"repetitive":{"acceptance_rate":null,"accept'
    'ed_per_verify_step":null,"accepted_tokens":0,"drafted_tokens":0,"histogram":'
    '[0],"lookup_hit_share":0.0,"mean_acceptance_length":null,"steps":35,"tokens_'
    'per_step":1.0,"verify_steps":0}},"device":"cpu","draft_tokens":0,"drafter":"'
    'none","e2e":{"count":12,"iqr_ns":1971833,"max_ns":7320708,"median_ns":571175'
    '0,"min_ns":4683833,"p25_ns":4754375,"p75_ns":6726208,"p90_ns":6892208},"pass'
    '_decode":{"count":3,"iqr_ns":326957,"max_ns":18807957,"median_ns":18593958,"'
    'min_ns":18481000,"p25_ns":18481000,"p75_ns":18807957,"p90_ns":18807957},"pas'
    's_e2e":{"count":3,"iqr_ns":334916,"max_ns":24168457,"median_ns":23912416,"mi'
    'n_ns":23833541,"p25_ns":23833541,"p75_ns":24168457,"p90_ns":24168457},"passe'
    's":[{"load_after":[3.51171875,3.2939453125,3.1005859375],"load_before":[3.51'
    '171875,3.2939453125,3.1005859375],"position":0,"repeat":0,"times":[[1312166,'
    '0,5414042],[1235792,0,3448041],[1643916,0,5676792],[1382625,0,4055083]]},{"l'
    'oad_after":[3.390625,3.2724609375,3.09375],"load_before":[3.390625,3.2724609'
    '375,3.09375],"position":9,"repeat":1,"times":[[1217500,0,5374000],[1267875,0'
    ',3486500],[1301500,0,5553291],[1644541,0,4067209]]},{"load_after":[3.390625,'
    '3.2724609375,3.09375],"load_before":[3.390625,3.2724609375,3.09375],"positio'
    'n":8,"repeat":2,"times":[[1216000,0,5406541],[1186875,0,3510167],[1308542,0,'
    '5583666],[1314167,0,4307583]]}],"side":"cpu-plain","timed_passes":3,"totals"'
    ':{"draft_ns":0,"ttft_ns":16031499,"verify_ns":55882915},"tpot":{"count":12,"'
    'iqr_ns":6102,"max_ns":331352,"median_ns":315377,"min_ns":308516,"p25_ns":311'
    '929,"p75_ns":318031,"p90_ns":319106},"trace":[{"accepted":[0,0,0,0,0,0,0,0,0'
    ',0,0,0,0,0,0,0,0],"drafted":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]},{"accepted"'
    ':[0,0,0,0,0,0,0,0,0,0,0],"drafted":[0,0,0,0,0,0,0,0,0,0,0]},{"accepted":[0,0'
    ',0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"drafted":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0'
    ',0,0]},{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0],"drafted":[0,0,0,0,0,0,0,0,0,'
    '0,0,0,0]}],"ttft":{"count":12,"iqr_ns":96667,"max_ns":1644541,"median_ns":13'
    '01500,"min_ns":1186875,"p25_ns":1217500,"p75_ns":1314167,"p90_ns":1643916}},'
    '{"acceptance":{"all":{"acceptance_rate":0.0,"accepted_per_verify_step":0.0,"'
    'accepted_tokens":0,"drafted_tokens":106,"histogram":[55,0,0],"lookup_hit_sha'
    're":0.9322033898305084,"mean_acceptance_length":1.0,"steps":59,"tokens_per_s'
    'tep":1.0,"verify_steps":55},"distinct":{"acceptance_rate":0.0,"accepted_per_'
    'verify_step":0.0,"accepted_tokens":0,"drafted_tokens":42,"histogram":[22,0,0'
    '],"lookup_hit_share":0.9166666666666666,"mean_acceptance_length":1.0,"steps"'
    ':24,"tokens_per_step":1.0,"verify_steps":22},"repetitive":{"acceptance_rate"'
    ':0.0,"accepted_per_verify_step":0.0,"accepted_tokens":0,"drafted_tokens":64,'
    '"histogram":[33,0,0],"lookup_hit_share":0.9428571428571428,"mean_acceptance_'
    'length":1.0,"steps":35,"tokens_per_step":1.0,"verify_steps":33}},"device":"c'
    'pu","draft_tokens":2,"drafter":"draft-model","e2e":{"count":12,"iqr_ns":4624'
    '750,"max_ns":17730417,"median_ns":12688791,"min_ns":10027959,"p25_ns":108412'
    '50,"p75_ns":15466000,"p90_ns":16934291},"pass_decode":{"count":3,"iqr_ns":42'
    '05167,"max_ns":50112084,"median_ns":49660708,"min_ns":45906917,"p25_ns":4590'
    '6917,"p75_ns":50112084,"p90_ns":50112084},"pass_e2e":{"count":3,"iqr_ns":458'
    '4084,"max_ns":56002667,"median_ns":55251500,"min_ns":51418583,"p25_ns":51418'
    '583,"p75_ns":56002667,"p90_ns":56002667},"passes":[{"load_after":[3.51171875'
    ',3.2939453125,3.1005859375],"load_before":[3.51171875,3.2939453125,3.1005859'
    '375],"position":1,"repeat":0,"times":[[1169166,2236293,11080582],[1336459,13'
    '72207,7319293],[1490125,2362582,11613293],[1515916,1650835,8271832]]},{"load'
    '_after":[3.51171875,3.2939453125,3.1005859375],"load_before":[3.51171875,3.2'
    '939453125,3.1005859375],"position":0,"repeat":1,"times":[[1426791,2434374,13'
    "073126],[1415000,1432415,7993835],[1535500,2435876,12843916],[1513292,162899"
    '8,8269544]]},{"load_after":[3.390625,3.2724609375,3.09375],"load_before":[3.'
    '390625,3.2724609375,3.09375],"position":9,"repeat":2,"times":[[1146833,23167'
    "91,11210834],[1317834,1429208,7410792],[1546459,2616915,13567043],[1579666,1"
    '780541,9328584]]}],"side":"cpu-draft-model-k2","timed_passes":3,"totals":{"d'
    'raft_ns":23697035,"ttft_ns":16993041,"verify_ns":121982674},"tpot":{"count":'
    '12,"iqr_ns":78111,"max_ns":912205,"median_ns":795742,"min_ns":761426,"p25_ns'
    '":776437,"p75_ns":854548,"p90_ns":899108},"trace":[{"accepted":[0,0,0,0,0,0,'
    '0,0,0,0,0,0,0,0,0,0,0],"drafted":[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,0]},{"acce'
    'pted":[0,0,0,0,0,0,0,0,0,0,0],"drafted":[2,2,2,2,2,2,2,2,2,1,0]},{"accepted"'
    ':[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"drafted":[2,2,2,2,2,2,2,2,2,2,2,2,2,'
    '2,2,2,1,0]},{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0],"drafted":[2,2,2,2,2,2,2'
    ',2,2,2,2,1,0]}],"ttft":{"count":12,"iqr_ns":198082,"max_ns":1579666,"median_'
    'ns":1426791,"min_ns":1146833,"p25_ns":1317834,"p75_ns":1515916,"p90_ns":1546'
    '459}},{"acceptance":{"all":{"acceptance_rate":0.0,"accepted_per_verify_step"'
    ':0.0,"accepted_tokens":0,"drafted_tokens":196,"histogram":[55,0,0,0,0],"look'
    'up_hit_share":0.9322033898305084,"mean_acceptance_length":1.0,"steps":59,"to'
    'kens_per_step":1.0,"verify_steps":55},"distinct":{"acceptance_rate":0.0,"acc'
    'epted_per_verify_step":0.0,"accepted_tokens":0,"drafted_tokens":76,"histogra'
    'm":[22,0,0,0,0],"lookup_hit_share":0.9166666666666666,"mean_acceptance_lengt'
    'h":1.0,"steps":24,"tokens_per_step":1.0,"verify_steps":22},"repetitive":{"ac'
    'ceptance_rate":0.0,"accepted_per_verify_step":0.0,"accepted_tokens":0,"draft'
    'ed_tokens":120,"histogram":[33,0,0,0,0],"lookup_hit_share":0.942857142857142'
    '8,"mean_acceptance_length":1.0,"steps":35,"tokens_per_step":1.0,"verify_step'
    's":33}},"device":"cpu","draft_tokens":4,"drafter":"draft-model","e2e":{"coun'
    't":12,"iqr_ns":6348124,"max_ns":18081000,"median_ns":12999083,"min_ns":10763'
    '750,"p25_ns":11060667,"p75_ns":17408791,"p90_ns":18080833},"pass_decode":{"c'
    'ount":3,"iqr_ns":1239002,"max_ns":53746209,"median_ns":53680458,"min_ns":525'
    '07207,"p25_ns":52507207,"p75_ns":53746209,"p90_ns":53746209},"pass_e2e":{"co'
    'unt":3,"iqr_ns":1231208,"max_ns":59331875,"median_ns":59309500,"min_ns":5810'
    '0667,"p25_ns":58100667,"p75_ns":59331875,"p90_ns":59331875},"passes":[{"load'
    '_after":[3.51171875,3.2939453125,3.1005859375],"load_before":[3.51171875,3.2'
    '939453125,3.1005859375],"position":2,"repeat":0,"times":[[1157042,4113000,12'
    "104417],[1484333,2354543,7218832],[1455625,4273167,12352041],[1488666,288191"
    '7,8448292]]},{"load_after":[3.51171875,3.2939453125,3.1005859375],"load_befo'
    're":[3.51171875,3.2939453125,3.1005859375],"position":1,"repeat":1,"times":['
    "[1170458,4185749,12052584],[1433625,2431459,7195583],[1472167,4273958,120948"
    '34],[1552792,2935208,8511083]]},{"load_after":[3.390625,3.2724609375,3.09375'
    '],"load_before":[3.390625,3.2724609375,3.09375],"position":0,"repeat":2,"tim'
    'es":[[1231292,3989415,11181418],[1367042,2353751,7042957],[1512959,4360207,1'
    '2207834],[1482167,2929544,8442081]]}],"side":"cpu-draft-model-k4","timed_pas'
    'ses":3,"totals":{"draft_ns":41081918,"ttft_ns":16808168,"verify_ns":11885195'
    '6},"tpot":{"count":12,"iqr_ns":48892,"max_ns":955196,"median_ns":880483,"min'
    '_ns":854246,"p25_ns":871554,"p75_ns":920446,"p90_ns":953965},"trace":[{"acce'
    'pted":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"drafted":[4,4,4,4,4,4,4,4,4,4,4,4'
    ',4,3,2,1,0]},{"accepted":[0,0,0,0,0,0,0,0,0,0,0],"drafted":[4,4,4,4,4,4,4,3,'
    '2,1,0]},{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"drafted":[4,4,4,4'
    ',4,4,4,4,4,4,4,4,4,4,3,2,1,0]},{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0],"draf'
    'ted":[4,4,4,4,4,4,4,4,4,3,2,1,0]}],"ttft":{"count":12,"iqr_ns":253041,"max_n'
    's":1552792,"median_ns":1455625,"min_ns":1157042,"p25_ns":1231292,"p75_ns":14'
    '84333,"p90_ns":1512959}},{"acceptance":{"all":{"acceptance_rate":0.241379310'
    '3448276,"accepted_per_verify_step":0.3888888888888889,"accepted_tokens":7,"d'
    'rafted_tokens":29,"histogram":[11,7,0],"lookup_hit_share":0.3461538461538461'
    '5,"mean_acceptance_length":1.3888888888888888,"steps":52,"tokens_per_step":1'
    '.1346153846153846,"verify_steps":18},"distinct":{"acceptance_rate":0.2857142'
    '857142857,"accepted_per_verify_step":0.4,"accepted_tokens":2,"drafted_tokens'
    '":7,"histogram":[3,2,0],"lookup_hit_share":0.22727272727272727,"mean_accepta'
    'nce_length":1.4,"steps":22,"tokens_per_step":1.0909090909090908,"verify_step'
    's":5},"repetitive":{"acceptance_rate":0.22727272727272727,"accepted_per_veri'
    'fy_step":0.38461538461538464,"accepted_tokens":5,"drafted_tokens":22,"histog'
    'ram":[8,5,0],"lookup_hit_share":0.43333333333333335,"mean_acceptance_length"'
    ':1.3846153846153846,"steps":30,"tokens_per_step":1.1666666666666667,"verify_'
    'steps":13}},"device":"cpu","draft_tokens":2,"drafter":"ngram","e2e":{"count"'
    ':12,"iqr_ns":2257208,"max_ns":8356417,"median_ns":5968083,"min_ns":5281209,"'
    'p25_ns":5800709,"p75_ns":8057917,"p90_ns":8311500},"pass_decode":{"count":3,'
    '"iqr_ns":154500,"max_ns":22790292,"median_ns":22684375,"min_ns":22635792,"p2'
    '5_ns":22635792,"p75_ns":22790292,"p90_ns":22790292},"pass_e2e":{"count":3,"i'
    'qr_ns":124710,"max_ns":27676835,"median_ns":27619292,"min_ns":27552125,"p25_'
    'ns":27552125,"p75_ns":27676835,"p90_ns":27676835},"passes":[{"load_after":[3'
    '.51171875,3.2939453125,3.1005859375],"load_before":[3.51171875,3.2939453125,'
    '3.1005859375],"position":3,"repeat":0,"times":[[1066500,42208,6901667],[1167'
    '042,26874,4606793],[1325209,42373,6690335],[1327792,33500,4446542]]},{"load_'
    'after":[3.51171875,3.2939453125,3.1005859375],"load_before":[3.51171875,3.29'
    '39453125,3.1005859375],"position":2,"repeat":1,"times":[[1077708,42875,69379'
    "17],[1225584,25500,4030125],[1333375,42999,6935126],[1346833,34249,4587001]]"
    '},{"load_after":[3.390625,3.2724609375,3.09375],"load_before":[3.390625,3.27'
    '24609375,3.09375],"position":1,"repeat":2,"times":[[1016084,43711,7296622],['
    '1201667,26126,4150707],[1316333,41458,6640126],[1333666,31958,4453667]]}],"s'
    'ide":"cpu-ngram-k2","timed_passes":3,"totals":{"draft_ns":433831,"ttft_ns":1'
    '4737793,"verify_ns":67676628},"tpot":{"count":12,"iqr_ns":52983,"max_ns":431'
    '784,"median_ns":374039,"min_ns":344618,"p25_ns":355480,"p75_ns":408463,"p90_'
    'ns":421242},"trace":[{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0],"drafted"'
    ':[0,0,0,2,0,0,2,0,0,2,0,0,2,2,1,0]},{"accepted":[0,0,0,0,1,0,0,0,0,0],"draft'
    'ed":[0,0,0,0,1,1,0,2,0,0]},{"accepted":[0,0,0,1,0,0,1,1,0,0,1,0,0,0],"drafte'
    'd":[0,0,0,2,0,0,1,1,2,0,2,2,1,0]},{"accepted":[0,0,0,0,0,0,1,0,0,0,0,0],"dra'
    'fted":[0,0,0,0,0,0,2,0,0,0,1,0]}],"ttft":{"count":12,"iqr_ns":250084,"max_ns'
    '":1346833,"median_ns":1225584,"min_ns":1016084,"p25_ns":1077708,"p75_ns":132'
    '7792,"p90_ns":1333666}},{"acceptance":{"all":{"acceptance_rate":0.175,"accep'
    'ted_per_verify_step":0.3888888888888889,"accepted_tokens":7,"drafted_tokens"'
    ':40,"histogram":[11,7,0,0,0],"lookup_hit_share":0.34615384615384615,"mean_ac'
    'ceptance_length":1.3888888888888888,"steps":52,"tokens_per_step":1.134615384'
    '6153846,"verify_steps":18},"distinct":{"acceptance_rate":0.25,"accepted_per_'
    'verify_step":0.4,"accepted_tokens":2,"drafted_tokens":8,"histogram":[3,2,0,0'
    ',0],"lookup_hit_share":0.22727272727272727,"mean_acceptance_length":1.4,"ste'
    'ps":22,"tokens_per_step":1.0909090909090908,"verify_steps":5},"repetitive":{'
    '"acceptance_rate":0.15625,"accepted_per_verify_step":0.38461538461538464,"ac'
    'cepted_tokens":5,"drafted_tokens":32,"histogram":[8,5,0,0,0],"lookup_hit_sha'
    're":0.43333333333333335,"mean_acceptance_length":1.3846153846153846,"steps":'
    '30,"tokens_per_step":1.1666666666666667,"verify_steps":13}},"device":"cpu","'
    'draft_tokens":4,"drafter":"ngram","e2e":{"count":12,"iqr_ns":2242375,"max_ns'
    '":9064375,"median_ns":6423583,"min_ns":5232042,"p25_ns":5855333,"p75_ns":809'
    '7708,"p90_ns":8786083},"pass_decode":{"count":3,"iqr_ns":2386668,"max_ns":24'
    '997417,"median_ns":22848124,"min_ns":22610749,"p25_ns":22610749,"p75_ns":249'
    '97417,"p90_ns":24997417},"pass_e2e":{"count":3,"iqr_ns":2908668,"max_ns":304'
    '24333,"median_ns":27730833,"min_ns":27515665,"p25_ns":27515665,"p75_ns":3042'
    '4333,"p90_ns":30424333},"passes":[{"load_after":[3.51171875,3.2939453125,3.1'
    '005859375],"load_before":[3.51171875,3.2939453125,3.1005859375],"position":4'
    ',"repeat":0,"times":[[1019541,39043,7020457],[1168000,24208,4098208],[130354'
    '2,42212,6945121],[1413833,34166,4407334]]},{"load_after":[3.51171875,3.29394'
    '53125,3.1005859375],"load_before":[3.51171875,3.2939453125,3.1005859375],"po'
    'sition":3,"repeat":1,"times":[[1012875,38373,7036960],[1171834,23252,4036956'
    '],[1322917,44086,6730705],[1375083,36207,4901585]]},{"load_after":[3.390625,'
    '3.2724609375,3.09375],"load_before":[3.390625,3.2724609375,3.09375],"positio'
    'n":2,"repeat":2,"times":[[1040375,42752,7702956],[1559333,34960,4555999],[14'
    '13208,47374,7603793],[1414000,38709,4970874]]}],"side":"cpu-ngram-k4","timed'
    '_passes":3,"totals":{"draft_ns":445342,"ttft_ns":15214541,"verify_ns":700109'
    '48},"tpot":{"count":12,"iqr_ns":41431,"max_ns":455629,"median_ns":385352,"mi'
    'n_ns":341653,"p25_ns":374765,"p75_ns":416196,"p90_ns":425064},"trace":[{"acc'
    'epted":[0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0],"drafted":[0,0,0,2,0,0,2,0,0,4,0,0,'
    '4,3,1,0]},{"accepted":[0,0,0,0,1,0,0,0,0,0],"drafted":[0,0,0,0,1,1,0,2,0,0]}'
    ',{"accepted":[0,0,0,1,0,0,1,1,0,0,1,0,0,0],"drafted":[0,0,0,3,0,0,1,1,4,0,4,'
    '2,1,0]},{"accepted":[0,0,0,0,0,0,1,0,0,0,0,0],"drafted":[0,0,0,0,0,0,3,0,0,0'
    ',1,0]}],"ttft":{"count":12,"iqr_ns":372833,"max_ns":1559333,"median_ns":1303'
    '542,"min_ns":1012875,"p25_ns":1040375,"p75_ns":1413208,"p90_ns":1414000}},{"'
    'acceptance":{"all":{"acceptance_rate":null,"accepted_per_verify_step":null,"'
    'accepted_tokens":0,"drafted_tokens":0,"histogram":[0],"lookup_hit_share":0.0'
    ',"mean_acceptance_length":null,"steps":59,"tokens_per_step":1.0,"verify_step'
    's":0},"distinct":{"acceptance_rate":null,"accepted_per_verify_step":null,"ac'
    'cepted_tokens":0,"drafted_tokens":0,"histogram":[0],"lookup_hit_share":0.0,"'
    'mean_acceptance_length":null,"steps":24,"tokens_per_step":1.0,"verify_steps"'
    ':0},"repetitive":{"acceptance_rate":null,"accepted_per_verify_step":null,"ac'
    'cepted_tokens":0,"drafted_tokens":0,"histogram":[0],"lookup_hit_share":0.0,"'
    'mean_acceptance_length":null,"steps":35,"tokens_per_step":1.0,"verify_steps"'
    ':0}},"device":"mps","draft_tokens":0,"drafter":"none","e2e":{"count":12,"iqr'
    '_ns":9073334,"max_ns":41473416,"median_ns":23466458,"min_ns":14802250,"p25_n'
    's":17098958,"p75_ns":26172292,"p90_ns":35306416},"pass_decode":{"count":3,"i'
    'qr_ns":11547501,"max_ns":87119792,"median_ns":78609916,"min_ns":75572291,"p2'
    '5_ns":75572291,"p75_ns":87119792,"p90_ns":87119792},"pass_e2e":{"count":3,"i'
    'qr_ns":21309666,"max_ns":110616541,"median_ns":97632623,"min_ns":89306875,"p'
    '25_ns":89306875,"p75_ns":110616541,"p90_ns":110616541},"passes":[{"load_afte'
    'r":[3.51171875,3.2939453125,3.1005859375],"load_before":[3.51171875,3.293945'
    '3125,3.1005859375],"position":5,"repeat":0,"times":[[6325708,0,28980708],[42'
    '45958,0,12853000],[4215291,0,21609667],[4235750,0,15166541]]},{"load_after":'
    '[3.51171875,3.2939453125,3.1005859375],"load_before":[3.51171875,3.293945312'
    '5,3.1005859375],"position":4,"repeat":1,"times":[[7222500,0,26377250],[21442'
    '50,0,12658000],[2130292,0,21699791],[2237542,0,14837250]]},{"load_after":[3.'
    '390625,3.2724609375,3.09375],"load_before":[3.390625,3.2724609375,3.09375],"'
    'position":3,"repeat":2,"times":[[7919041,0,33554375],[6399041,0,17067417],[4'
    '194125,0,21978167],[4984542,0,14519833]]}],"side":"mps-plain","timed_passes"'
    ':3,"totals":{"draft_ns":0,"ttft_ns":56254040,"verify_ns":241301999},"tpot":{'
    '"count":12,"iqr_ns":400856,"max_ns":1973786,"median_ns":1200537,"min_ns":111'
    '6910,"p25_ns":1150727,"p75_ns":1551583,"p90_ns":1704747},"trace":[{"accepted'
    '":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"drafted":[0,0,0,0,0,0,0,0,0,0,0,0,0,0'
    ',0,0,0]},{"accepted":[0,0,0,0,0,0,0,0,0,0,0],"drafted":[0,0,0,0,0,0,0,0,0,0,'
    '0]},{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"drafted":[0,0,0,0,0,0'
    ',0,0,0,0,0,0,0,0,0,0,0,0]},{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0],"drafted"'
    ':[0,0,0,0,0,0,0,0,0,0,0,0,0]}],"ttft":{"count":12,"iqr_ns":4088166,"max_ns":'
    '7919041,"median_ns":4235750,"min_ns":2130292,"p25_ns":2237542,"p75_ns":63257'
    '08,"p90_ns":7222500}},{"acceptance":{"all":{"acceptance_rate":0.0,"accepted_'
    'per_verify_step":0.0,"accepted_tokens":0,"drafted_tokens":106,"histogram":[5'
    '5,0,0],"lookup_hit_share":0.9322033898305084,"mean_acceptance_length":1.0,"s'
    'teps":59,"tokens_per_step":1.0,"verify_steps":55},"distinct":{"acceptance_ra'
    'te":0.0,"accepted_per_verify_step":0.0,"accepted_tokens":0,"drafted_tokens":'
    '42,"histogram":[22,0,0],"lookup_hit_share":0.9166666666666666,"mean_acceptan'
    'ce_length":1.0,"steps":24,"tokens_per_step":1.0,"verify_steps":22},"repetiti'
    've":{"acceptance_rate":0.0,"accepted_per_verify_step":0.0,"accepted_tokens":'
    '0,"drafted_tokens":64,"histogram":[33,0,0],"lookup_hit_share":0.942857142857'
    '1428,"mean_acceptance_length":1.0,"steps":35,"tokens_per_step":1.0,"verify_s'
    'teps":33}},"device":"mps","draft_tokens":2,"drafter":"draft-model","e2e":{"c'
    'ount":12,"iqr_ns":18036000,"max_ns":56462459,"median_ns":42708500,"min_ns":3'
    '0005500,"p25_ns":31518333,"p75_ns":49554333,"p90_ns":52429792},"pass_decode"'
    ':{"count":3,"iqr_ns":2825917,"max_ns":150458542,"median_ns":148427166,"min_n'
    's":147632625,"p25_ns":147632625,"p75_ns":150458542,"p90_ns":150458542},"pass'
    '_e2e":{"count":3,"iqr_ns":5532293,"max_ns":176635667,"median_ns":172223791,"'
    'min_ns":171103374,"p25_ns":171103374,"p75_ns":176635667,"p90_ns":176635667},'
    '"passes":[{"load_after":[3.51171875,3.2939453125,3.1005859375],"load_before"'
    ':[3.51171875,3.2939453125,3.1005859375],"position":6,"repeat":0,"times":[[55'
    "17083,15349920,30272038],[4535708,7918168,17551624],[6891667,14191543,272875"
    '40],[6852167,13089667,22766666]]},{"load_after":[3.51171875,3.2939453125,3.1'
    '005859375],"load_before":[3.51171875,3.2939453125,3.1005859375],"position":5'
    ',"repeat":1,"times":[[5596250,14452582,32380960],[6137125,7576208,17805000],'
    '[7158792,16427374,32876293],[7284958,9424708,19515417]]},{"load_after":[3.39'
    '0625,3.2724609375,3.09375],"load_before":[3.390625,3.2724609375,3.09375],"po'
    'sition":4,"repeat":2,"times":[[5333333,14916375,29304625],[4970291,7780629,1'
    '8270330],[6464208,15159292,27144833],[6702917,11493124,23563417]]}],"side":"'
    'mps-draft-model-k2","timed_passes":3,"totals":{"draft_ns":147779590,"ttft_ns'
    '":73444499,"verify_ns":298738743},"tpot":{"count":12,"iqr_ns":389275,"max_ns'
    '":2758179,"median_ns":2368269,"min_ns":2226163,"p25_ns":2307382,"p75_ns":269'
    '6657,"p90_ns":2754914},"trace":[{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0'
    ',0],"drafted":[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,0]},{"accepted":[0,0,0,0,0,0,'
    '0,0,0,0,0],"drafted":[2,2,2,2,2,2,2,2,2,1,0]},{"accepted":[0,0,0,0,0,0,0,0,0'
    ',0,0,0,0,0,0,0,0,0],"drafted":[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,0]},{"accep'
    'ted":[0,0,0,0,0,0,0,0,0,0,0,0,0],"drafted":[2,2,2,2,2,2,2,2,2,2,2,1,0]}],"tt'
    'ft":{"count":12,"iqr_ns":1518834,"max_ns":7284958,"median_ns":6137125,"min_n'
    's":4535708,"p25_ns":5333333,"p75_ns":6852167,"p90_ns":7158792}},{"acceptance'
    '":{"all":{"acceptance_rate":0.0,"accepted_per_verify_step":0.0,"accepted_tok'
    'ens":0,"drafted_tokens":196,"histogram":[55,0,0,0,0],"lookup_hit_share":0.93'
    '22033898305084,"mean_acceptance_length":1.0,"steps":59,"tokens_per_step":1.0'
    ',"verify_steps":55},"distinct":{"acceptance_rate":0.0,"accepted_per_verify_s'
    'tep":0.0,"accepted_tokens":0,"drafted_tokens":76,"histogram":[22,0,0,0,0],"l'
    'ookup_hit_share":0.9166666666666666,"mean_acceptance_length":1.0,"steps":24,'
    '"tokens_per_step":1.0,"verify_steps":22},"repetitive":{"acceptance_rate":0.0'
    ',"accepted_per_verify_step":0.0,"accepted_tokens":0,"drafted_tokens":120,"hi'
    'stogram":[33,0,0,0,0],"lookup_hit_share":0.9428571428571428,"mean_acceptance'
    '_length":1.0,"steps":35,"tokens_per_step":1.0,"verify_steps":33}},"device":"'
    'mps","draft_tokens":4,"drafter":"draft-model","e2e":{"count":12,"iqr_ns":160'
    '86041,"max_ns":67935125,"median_ns":61446833,"min_ns":45241834,"p25_ns":4774'
    '3042,"p75_ns":63829083,"p90_ns":65185791},"pass_decode":{"count":3,"iqr_ns":'
    '18186790,"max_ns":213035832,"median_ns":198591250,"min_ns":194849042,"p25_ns'
    '":194849042,"p75_ns":213035832,"p90_ns":213035832},"pass_e2e":{"count":3,"iq'
    'r_ns":17935248,"max_ns":241081957,"median_ns":228324416,"min_ns":223146709,"'
    'p25_ns":223146709,"p75_ns":241081957,"p90_ns":241081957},"passes":[{"load_af'
    'ter":[3.51171875,3.2939453125,3.1005859375],"load_before":[3.51171875,3.2939'
    '453125,3.1005859375],"position":7,"repeat":0,"times":[[6648542,19377625,3542'
    "0666],[6197542,13582374,26734292],[6655041,20610080,37920670],[8545000,21475"
    '751,37914374]]},{"load_after":[3.390625,3.2724609375,3.09375],"load_before":'
    '[3.51171875,3.2939453125,3.1005859375],"position":6,"repeat":1,"times":[[803'
    "0375,20621794,34060748],[6053834,12446582,26741418],[6940958,20435542,363418"
    '75],[7272500,16433708,27767375]]},{"load_after":[3.390625,3.2724609375,3.093'
    '75],"load_before":[3.390625,3.2724609375,3.09375],"position":5,"repeat":2,"t'
    'imes":[[8934500,20715251,34179332],[7921375,11981583,27840084],[6563458,2128'
    '0375,37106958],[6313833,14742375,30745292]]}],"side":"mps-draft-model-k4","t'
    'imed_passes":3,"totals":{"draft_ns":213703040,"ttft_ns":86076958,"verify_ns"'
    ':392773084},"tpot":{"count":12,"iqr_ns":339117,"max_ns":4568471,"median_ns":'
    '3251708,"min_ns":3154300,"p25_ns":3223428,"p75_ns":3562545,"p90_ns":3665151}'
    ',"trace":[{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"drafted":[4,4,4,4'
    ',4,4,4,4,4,4,4,4,4,3,2,1,0]},{"accepted":[0,0,0,0,0,0,0,0,0,0,0],"drafted":['
    '4,4,4,4,4,4,4,3,2,1,0]},{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"d'
    'rafted":[4,4,4,4,4,4,4,4,4,4,4,4,4,4,3,2,1,0]},{"accepted":[0,0,0,0,0,0,0,0,'
    '0,0,0,0,0],"drafted":[4,4,4,4,4,4,4,4,4,3,2,1,0]}],"ttft":{"count":12,"iqr_n'
    's":1607542,"max_ns":8934500,"median_ns":6655041,"min_ns":6053834,"p25_ns":63'
    '13833,"p75_ns":7921375,"p90_ns":8545000}},{"acceptance":{"all":{"acceptance_'
    'rate":0.2413793103448276,"accepted_per_verify_step":0.3888888888888889,"acce'
    'pted_tokens":7,"drafted_tokens":29,"histogram":[11,7,0],"lookup_hit_share":0'
    '.34615384615384615,"mean_acceptance_length":1.3888888888888888,"steps":52,"t'
    'okens_per_step":1.1346153846153846,"verify_steps":18},"distinct":{"acceptanc'
    'e_rate":0.2857142857142857,"accepted_per_verify_step":0.4,"accepted_tokens":'
    '2,"drafted_tokens":7,"histogram":[3,2,0],"lookup_hit_share":0.22727272727272'
    '727,"mean_acceptance_length":1.4,"steps":22,"tokens_per_step":1.090909090909'
    '0908,"verify_steps":5},"repetitive":{"acceptance_rate":0.22727272727272727,"'
    'accepted_per_verify_step":0.38461538461538464,"accepted_tokens":5,"drafted_t'
    'okens":22,"histogram":[8,5,0],"lookup_hit_share":0.43333333333333335,"mean_a'
    'cceptance_length":1.3846153846153846,"steps":30,"tokens_per_step":1.16666666'
    '66666667,"verify_steps":13}},"device":"mps","draft_tokens":2,"drafter":"ngra'
    'm","e2e":{"count":12,"iqr_ns":4628958,"max_ns":25509125,"median_ns":21465750'
    ',"min_ns":16015667,"p25_ns":18915250,"p75_ns":23544208,"p90_ns":24965875},"p'
    'ass_decode":{"count":3,"iqr_ns":2776873,"max_ns":70795499,"median_ns":689457'
    '10,"min_ns":68018626,"p25_ns":68018626,"p75_ns":70795499,"p90_ns":70795499},'
    '"pass_e2e":{"count":3,"iqr_ns":2863957,"max_ns":87245541,"median_ns":8723108'
    '3,"min_ns":84381584,"p25_ns":84381584,"p75_ns":87245541,"p90_ns":87245541},"'
    'passes":[{"load_after":[3.51171875,3.2939453125,3.1005859375],"load_before":'
    '[3.51171875,3.2939453125,3.1005859375],"position":8,"repeat":0,"times":[[397'
    "7333,61539,20927003],[3911334,36208,12068125],[3963958,59503,17910831],[4510"
    '333,59875,16895542]]},{"load_after":[3.390625,3.2724609375,3.09375],"load_be'
    'fore":[3.390625,3.2724609375,3.09375],"position":7,"repeat":1,"times":[[3857'
    "083,60501,21591541],[5563916,33251,13318083],[4470541,58876,19014791],[43938"
    '33,52709,14815958]]},{"load_after":[3.390625,3.2724609375,3.09375],"load_bef'
    'ore":[3.390625,3.2724609375,3.09375],"position":6,"repeat":2,"times":[[36120'
    "42,61547,21010161],[4753750,32418,13755040],[3968500,58000,18605708],[411575"
    '0,43252,17229373]]}],"side":"mps-ngram-k2","timed_passes":3,"totals":{"draft'
    '_ns":617679,"ttft_ns":51098373,"verify_ns":207142156},"tpot":{"count":12,"iq'
    'r_ns":193757,"max_ns":1328663,"median_ns":1213757,"min_ns":998351,"p25_ns":1'
    '059648,"p75_ns":1253405,"p90_ns":1304262},"trace":[{"accepted":[0,0,0,0,0,0,'
    '0,0,0,0,0,0,0,1,0,0],"drafted":[0,0,0,2,0,0,2,0,0,2,0,0,2,2,1,0]},{"accepted'
    '":[0,0,0,0,1,0,0,0,0,0],"drafted":[0,0,0,0,1,1,0,2,0,0]},{"accepted":[0,0,0,'
    '1,0,0,1,1,0,0,1,0,0,0],"drafted":[0,0,0,2,0,0,1,1,2,0,2,2,1,0]},{"accepted":'
    '[0,0,0,0,0,0,1,0,0,0,0,0],"drafted":[0,0,0,0,0,0,2,0,0,0,1,0]}],"ttft":{"cou'
    'nt":12,"iqr_ns":559207,"max_ns":5563916,"median_ns":3977333,"min_ns":3612042'
    ',"p25_ns":3911334,"p75_ns":4470541,"p90_ns":4753750}},{"acceptance":{"all":{'
    '"acceptance_rate":0.175,"accepted_per_verify_step":0.3888888888888889,"accep'
    'ted_tokens":7,"drafted_tokens":40,"histogram":[11,7,0,0,0],"lookup_hit_share'
    '":0.34615384615384615,"mean_acceptance_length":1.3888888888888888,"steps":52'
    ',"tokens_per_step":1.1346153846153846,"verify_steps":18},"distinct":{"accept'
    'ance_rate":0.25,"accepted_per_verify_step":0.4,"accepted_tokens":2,"drafted_'
    'tokens":8,"histogram":[3,2,0,0,0],"lookup_hit_share":0.22727272727272727,"me'
    'an_acceptance_length":1.4,"steps":22,"tokens_per_step":1.0909090909090908,"v'
    'erify_steps":5},"repetitive":{"acceptance_rate":0.15625,"accepted_per_verify'
    '_step":0.38461538461538464,"accepted_tokens":5,"drafted_tokens":32,"histogra'
    'm":[8,5,0,0,0],"lookup_hit_share":0.43333333333333335,"mean_acceptance_lengt'
    'h":1.3846153846153846,"steps":30,"tokens_per_step":1.1666666666666667,"verif'
    'y_steps":13}},"device":"mps","draft_tokens":4,"drafter":"ngram","e2e":{"coun'
    't":12,"iqr_ns":6702666,"max_ns":37017541,"median_ns":21829542,"min_ns":16430'
    '792,"p25_ns":18016042,"p75_ns":24718708,"p90_ns":32296375},"pass_decode":{"c'
    'ount":3,"iqr_ns":15128208,"max_ns":91599834,"median_ns":77299084,"min_ns":76'
    '471626,"p25_ns":76471626,"p75_ns":91599834,"p90_ns":91599834},"pass_e2e":{"c'
    'ount":3,"iqr_ns":9904083,"max_ns":101581833,"median_ns":91748167,"min_ns":91'
    '677750,"p25_ns":91677750,"p75_ns":101581833,"p90_ns":101581833},"passes":[{"'
    'load_after":[3.51171875,3.2939453125,3.1005859375],"load_before":[3.51171875'
    ',3.2939453125,3.1005859375],"position":9,"repeat":0,"times":[[2242958,58664,'
    "28837586],[3667459,34252,12729081],[4112000,62501,19309166],[4426666,51794,1"
    '6216040]]},{"load_after":[3.390625,3.2724609375,3.09375],"load_before":[3.39'
    '0625,3.2724609375,3.09375],"position":8,"repeat":1,"times":[[2137166,66291,3'
    "4814084],[3373416,33708,21311584],[2245625,57544,19526373],[2225792,58124,15"
    '732126]]},{"load_after":[3.390625,3.2724609375,3.09375],"load_before":[3.390'
    '625,3.2724609375,3.09375],"position":7,"repeat":2,"times":[[2168500,52209,30'
    "075666],[4460666,38626,13088666],[4713792,68747,18589128],[3863166,43918,145"
    '14666]]}],"side":"mps-ngram-k4","timed_passes":3,"totals":{"draft_ns":626378'
    ',"ttft_ns":39637206,"verify_ns":244744166},"tpot":{"count":12,"iqr_ns":61178'
    '4,"max_ns":2051786,"median_ns":1193390,"min_ns":1036548,"p25_ns":1087995,"p7'
    '5_ns":1699779,"p90_ns":1940481},"trace":[{"accepted":[0,0,0,0,0,0,0,0,0,0,0,'
    '0,0,1,0,0],"drafted":[0,0,0,2,0,0,2,0,0,4,0,0,4,3,1,0]},{"accepted":[0,0,0,0'
    ',1,0,0,0,0,0],"drafted":[0,0,0,0,1,1,0,2,0,0]},{"accepted":[0,0,0,1,0,0,1,1,'
    '0,0,1,0,0,0],"drafted":[0,0,0,3,0,0,1,1,4,0,4,2,1,0]},{"accepted":[0,0,0,0,0'
    ',0,1,0,0,0,0,0],"drafted":[0,0,0,0,0,0,3,0,0,0,1,0]}],"ttft":{"count":12,"iq'
    'r_ns":1886208,"max_ns":4713792,"median_ns":3373416,"min_ns":2137166,"p25_ns"'
    ':2225792,"p75_ns":4112000,"p90_ns":4460666}}],"speedups":[{"draft_cost":0.43'
    '796242844046435,"e2e_speedup":0.43279215948888267,"median_repeat":2,"plain_m'
    'edian_repeat":0,"plain_side":"cpu-plain","plain_step_ns":315151.83050847455,'
    '"side":"cpu-draft-model-k2","speedup":0.3744199136266845,"step_cost":2.67079'
    '81162482994,"tokens_per_step":1.0,"verify_cost":2.2328356878078353},{"draft_'
    'cost":0.7435949892970609,"e2e_speedup":0.40318019878771527,"median_repeat":1'
    ',"plain_median_repeat":0,"plain_side":"cpu-plain","plain_step_ns":315151.830'
    '50847455,"side":"cpu-draft-model-k4","speedup":0.346382253295976,"step_cost"'
    ':2.8869839331679676,"tokens_per_step":1.0,"verify_cost":2.143388943870907},{'
    '"draft_cost":0.008741391031017048,"e2e_speedup":0.8657867116941304,"median_r'
    'epeat":2,"plain_median_repeat":0,"plain_side":"cpu-plain","plain_step_ns":31'
    '5151.83050847455,"side":"cpu-ngram-k2","speedup":0.8196813004546081,"step_co'
    'st":1.3842152846308793,"tokens_per_step":1.1346153846153846,"verify_cost":1.'
    '3754738935998623},{"draft_cost":0.008659928464603726,"e2e_speedup":0.8623042'
    '805818346,"median_repeat":1,"plain_median_repeat":0,"plain_side":"cpu-plain"'
    ',"plain_step_ns":315151.83050847455,"side":"cpu-ngram-k4","speedup":0.813806'
    '7703063936,"step_cost":1.3942073548837746,"tokens_per_step":1.13461538461538'
    '46,"verify_cost":1.385547426419171},{"draft_cost":0.6430397152440667,"e2e_sp'
    'eedup":0.5668939374351596,"median_repeat":0,"plain_median_repeat":0,"plain_s'
    'ide":"mps-plain","plain_step_ns":1332371.4576271186,"side":"mps-draft-model-'
    'k2","speedup":0.529619463326545,"step_cost":1.8881481313375275,"tokens_per_s'
    'tep":1.0,"verify_cost":1.2451084160934607},{"draft_cost":0.8741846766507166,'
    '"e2e_speedup":0.42760482961226537,"median_repeat":2,"plain_median_repeat":0,'
    '"plain_side":"mps-plain","plain_step_ns":1332371.4576271186,"side":"mps-draf'
    't-model-k4","speedup":0.39583776223776224,"step_cost":2.526287523319577,"tok'
    'ens_per_step":1.0,"verify_cost":1.6521028466688605},{"draft_cost":0.00296372'
    '9400636546,"e2e_speedup":1.1192412113007928,"median_repeat":1,"plain_median_'
    'repeat":0,"plain_side":"mps-plain","plain_step_ns":1332371.4576271186,"side"'
    ':"mps-ngram-k2","speedup":1.1401712448823864,"step_cost":0.9951271703334573,'
    '"tokens_per_step":1.1346153846153846,"verify_cost":0.9921634409328207},{"dra'
    'ft_cost":0.0029907777596599704,"e2e_speedup":1.0641370415607323,"median_repe'
    'at":0,"plain_median_repeat":0,"plain_side":"mps-plain","plain_step_ns":13323'
    '71.4576271186,"side":"mps-ngram-k4","speedup":1.0169579241068367,"step_cost"'
    ':1.1156955049166688,"tokens_per_step":1.1346153846153846,"verify_cost":1.112'
    '7047271570087}],"summary":{"checked_passes":40,"devices":["cpu","mps"],"labe'
    'l":"host-specific in-process speculative decoding measurement","load_average'
    '_after":[3.390625,3.2724609375,3.09375],"load_average_before":[3.51171875,3.'
    '2939453125,3.1005859375],"measured":true,"mismatched_passes":0,"rows":[{"acc'
    'eptance_rate":null,"device":"cpu","draft_tokens":0,"drafter":"none","e2e_med'
    'ian_ns":5711750,"e2e_p90_ns":6892208,"load_average_first_pass":[3.51171875,3'
    '.2939453125,3.1005859375],"load_average_last_pass":[3.390625,3.2724609375,3.'
    '09375],"mean_acceptance_length":null,"side":"cpu-plain","speedup":null,"tpot'
    '_median_ns":315377,"tpot_p90_ns":319106,"ttft_median_ns":1301500},{"acceptan'
    'ce_rate":0.0,"device":"cpu","draft_tokens":2,"drafter":"draft-model","e2e_me'
    'dian_ns":12688791,"e2e_p90_ns":16934291,"load_average_first_pass":[3.5117187'
    '5,3.2939453125,3.1005859375],"load_average_last_pass":[3.390625,3.2724609375'
    ',3.09375],"mean_acceptance_length":1.0,"side":"cpu-draft-model-k2","speedup"'
    ':0.3744199136266845,"tpot_median_ns":795742,"tpot_p90_ns":899108,"ttft_media'
    'n_ns":1426791},{"acceptance_rate":0.0,"device":"cpu","draft_tokens":4,"draft'
    'er":"draft-model","e2e_median_ns":12999083,"e2e_p90_ns":18080833,"load_avera'
    'ge_first_pass":[3.51171875,3.2939453125,3.1005859375],"load_average_last_pas'
    's":[3.390625,3.2724609375,3.09375],"mean_acceptance_length":1.0,"side":"cpu-'
    'draft-model-k4","speedup":0.346382253295976,"tpot_median_ns":880483,"tpot_p9'
    '0_ns":953965,"ttft_median_ns":1455625},{"acceptance_rate":0.2413793103448276'
    ',"device":"cpu","draft_tokens":2,"drafter":"ngram","e2e_median_ns":5968083,"'
    'e2e_p90_ns":8311500,"load_average_first_pass":[3.51171875,3.2939453125,3.100'
    '5859375],"load_average_last_pass":[3.390625,3.2724609375,3.09375],"mean_acce'
    'ptance_length":1.3888888888888888,"side":"cpu-ngram-k2","speedup":0.81968130'
    '04546081,"tpot_median_ns":374039,"tpot_p90_ns":421242,"ttft_median_ns":12255'
    '84},{"acceptance_rate":0.175,"device":"cpu","draft_tokens":4,"drafter":"ngra'
    'm","e2e_median_ns":6423583,"e2e_p90_ns":8786083,"load_average_first_pass":[3'
    '.51171875,3.2939453125,3.1005859375],"load_average_last_pass":[3.390625,3.27'
    '24609375,3.09375],"mean_acceptance_length":1.3888888888888888,"side":"cpu-ng'
    'ram-k4","speedup":0.8138067703063936,"tpot_median_ns":385352,"tpot_p90_ns":4'
    '25064,"ttft_median_ns":1303542},{"acceptance_rate":null,"device":"mps","draf'
    't_tokens":0,"drafter":"none","e2e_median_ns":23466458,"e2e_p90_ns":35306416,'
    '"load_average_first_pass":[3.51171875,3.2939453125,3.1005859375],"load_avera'
    'ge_last_pass":[3.390625,3.2724609375,3.09375],"mean_acceptance_length":null,'
    '"side":"mps-plain","speedup":null,"tpot_median_ns":1200537,"tpot_p90_ns":170'
    '4747,"ttft_median_ns":4235750},{"acceptance_rate":0.0,"device":"mps","draft_'
    'tokens":2,"drafter":"draft-model","e2e_median_ns":42708500,"e2e_p90_ns":5242'
    '9792,"load_average_first_pass":[3.51171875,3.2939453125,3.1005859375],"load_'
    'average_last_pass":[3.390625,3.2724609375,3.09375],"mean_acceptance_length":'
    '1.0,"side":"mps-draft-model-k2","speedup":0.529619463326545,"tpot_median_ns"'
    ':2368269,"tpot_p90_ns":2754914,"ttft_median_ns":6137125},{"acceptance_rate":'
    '0.0,"device":"mps","draft_tokens":4,"drafter":"draft-model","e2e_median_ns":'
    '61446833,"e2e_p90_ns":65185791,"load_average_first_pass":[3.51171875,3.29394'
    '53125,3.1005859375],"load_average_last_pass":[3.390625,3.2724609375,3.09375]'
    ',"mean_acceptance_length":1.0,"side":"mps-draft-model-k4","speedup":0.395837'
    '76223776224,"tpot_median_ns":3251708,"tpot_p90_ns":3665151,"ttft_median_ns":'
    '6655041},{"acceptance_rate":0.2413793103448276,"device":"mps","draft_tokens"'
    ':2,"drafter":"ngram","e2e_median_ns":21465750,"e2e_p90_ns":24965875,"load_av'
    'erage_first_pass":[3.51171875,3.2939453125,3.1005859375],"load_average_last_'
    'pass":[3.390625,3.2724609375,3.09375],"mean_acceptance_length":1.38888888888'
    '88888,"side":"mps-ngram-k2","speedup":1.1401712448823864,"tpot_median_ns":12'
    '13757,"tpot_p90_ns":1304262,"ttft_median_ns":3977333},{"acceptance_rate":0.1'
    '75,"device":"mps","draft_tokens":4,"drafter":"ngram","e2e_median_ns":2182954'
    '2,"e2e_p90_ns":32296375,"load_average_first_pass":[3.51171875,3.2939453125,3'
    '.1005859375],"load_average_last_pass":[3.390625,3.2724609375,3.09375],"mean_'
    'acceptance_length":1.3888888888888888,"side":"mps-ngram-k4","speedup":1.0169'
    '579241068367,"tpot_median_ns":1193390,"tpot_p90_ns":1940481,"ttft_median_ns"'
    ':3373416}],"skipped":{},"timed_passes":30},"timer":"time.perf_counter_ns","v'
    'erification":{"cannot_recompute":["the raw times of each pass: checked for f'
    "orm, then used for every statistic; the CPU that verifies cannot observe the"
    'm again","the reference outputs: checked for count, length and vocabulary, t'
    'hen hashed; the verifier has no model to generate them","the accepted counts'
    " of each draft-model trace: checked against the token identity only; the ver"
    'ifier has no draft model to propose the drafts","the model digests, the refe'
    "rence lead and the token check of each pass: the lead must be above zero, th"
    'e counts complete and the mismatches zero","the environment, the load averag'
    'es and the elapsed times: checked for form and bounds only"],"recomputed":["'
    'the config through its parser, and its digest","the request mix and its dige'
    'st, from the SHA-256 draw rule","both parameter counts, with a closed form o'
    'f the verifier\'s own","the sides, the rotation positions of the timed passes'
    ' and every pass count","each plain and n-gram trace and each lookup source c'
    "ount, from the reference outputs and a direct n-gram search of the verifier'"
    's own","each draft length of a draft-model trace, from its accepted counts",'
    '"the acceptance figures of each side, from its trace","each TTFT, TPOT and e'
    "nd-to-end latency, each nearest-rank statistic and each pass sum, from the r"
    'aw times","each speedup and its parts and each model row, with exact fractio'
    'ns of the verifier\'s own","the digest and the lengths of the reference outpu'
    'ts","the summary and the SHA-256 seal"]}}'
)


def recorded():
    return json.loads(RECORDED_REPORT_JSON)


def test_the_recorded_report_is_canonical_and_keeps_its_digest():
    report = recorded()

    assert canonical_json_bytes(report).decode("ascii") == RECORDED_REPORT_JSON
    assert report[DIGEST_FIELD] == RECORDED_SHA256


def test_the_recorded_report_verifies_against_its_config():
    summary = verify_report(recorded(), config=recorded_config())

    assert summary["report_sha256"] == RECORDED_SHA256
    assert summary["measured"] is True
    assert summary["scope"] == "local_engine_this_host"
    assert summary["devices"] == ["cpu", "mps"]
    assert summary["skipped"] == {}
    assert summary["timed_passes"] == 30
    assert summary["checked_passes"] == 40
    assert summary["mismatched_passes"] == 0
    assert summary["load_average_before"] == RECORDED_LOAD_BEFORE
    assert summary["load_average_after"] == RECORDED_LOAD_AFTER


def test_the_cli_verifies_the_recorded_file(tmp_path, capsys):
    path = tmp_path / "recorded.json"
    path.write_text(RECORDED_REPORT_JSON + "\n", encoding="ascii")

    assert main(["verify", "--report", str(path)]) == EXIT_OK
    assert capsys.readouterr().out.startswith(
        f"verified_spec_decode_measurement={RECORDED_SHA256} devices=cpu,mps"
    )


def test_in_this_recording_the_draft_model_accepted_no_draft():
    for side in recorded()["sides"]:
        if side["drafter"] == "draft-model":
            assert side["acceptance"]["all"]["drafted_tokens"] > 0
            assert side["acceptance"]["all"]["accepted_tokens"] == 0


def test_in_this_recording_every_ngram_draft_started_in_the_output():
    for row in recorded()["lookup_sources"]:
        for kind in ("repetitive", "distinct"):
            assert row[kind]["prompt"]["verify_steps"] == 0
            assert row[kind]["output"]["accepted_tokens"] > 0


def test_a_resealed_edit_of_the_recorded_report_fails(tmp_path):
    report = recorded()
    unsigned = {key: value for key, value in report.items() if key != DIGEST_FIELD}
    edited = copy.deepcopy(unsigned)
    edited["sides"][6]["passes"][0]["times"][0][2] += 1
    path = tmp_path / "edited.json"
    path.write_text(json.dumps(seal_report(edited), sort_keys=True))

    with pytest.raises(SpecDecodeVerificationError, match="side mps-draft-model-k2"):
        verify_report(seal_report(edited))
    assert main(["verify", "--report", str(path)]) == EXIT_REJECTED
