"""One real Day 88 report from the development host, verified on any host.

``RECORDED_REPORT_JSON`` is the canonical file that ``spec_decode_cli run``
wrote on 2026-12-05 at 17:28 IST under the shared timing lock, at commit
7ee63460, on the CPU and on the Apple GPU through MPS. The ``uptime``
command printed load averages of 3.29, 3.25 and 2.96 before the run and
3.11, 3.21 and 2.95 after it, from other jobs. The run is short: the two
pinned models, the first 4 prompts of the pinned mix with outputs of 12 to 20
tokens, k = 2 and 4, and one warmup and three timed passes of each side.
So it describes that moment only. The report is here to be verified, by a
host without torch or MPS too: the verifier needs no model and no device.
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

RECORDED_SHA256 = "5547f267f86aa0b8341af85714c0a81d5bb0f81c4b63b064b09d1a21097fced4"
RECORDED_LOAD_BEFORE = [3.29248046875, 3.24560546875, 2.95751953125]
RECORDED_LOAD_AFTER = [3.10888671875, 3.2080078125, 2.94580078125]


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
    '[3.10888671875,3.2080078125,2.94580078125],"before":[3.29248046875,3.2456054'
    '6875,2.95751953125],"source":"os.getloadavg(): the 1, 5 and 15 minute load a'
    "verages that uptime prints, read before and after the run and before and aft"
    'er each timed pass"},"kind":"speculative_decoding_measurement","label":"host'
    '-specific in-process speculative decoding measurement","lookup_sources":[{"d'
    'istinct":{"output":{"accepted_tokens":2,"drafted_tokens":7,"verify_steps":5}'
    ',"prompt":{"accepted_tokens":0,"drafted_tokens":0,"verify_steps":0}},"draft_'
    'tokens":2,"repetitive":{"output":{"accepted_tokens":5,"drafted_tokens":22,"v'
    'erify_steps":13},"prompt":{"accepted_tokens":0,"drafted_tokens":0,"verify_st'
    'eps":0}}},{"distinct":{"output":{"accepted_tokens":2,"drafted_tokens":8,"ver'
    'ify_steps":5},"prompt":{"accepted_tokens":0,"drafted_tokens":0,"verify_steps'
    '":0}},"draft_tokens":4,"repetitive":{"output":{"accepted_tokens":5,"drafted_'
    'tokens":32,"verify_steps":13},"prompt":{"accepted_tokens":0,"drafted_tokens"'
    ':0,"verify_steps":0}}}],"measured":true,"measurement_scope":"local_engine_th'
    'is_host","method":{"acceptance":"a step with d >= 1 drafts is a verify step,'
    " a step with d = 0 a plain step; acceptance_rate = accepted / drafted tokens"
    "; accepted_per_verify_step = accepted / verify steps; mean_acceptance_length"
    " = 1 + accepted / verify steps; tokens_per_step = output tokens after the fi"
    "rst / steps; histogram[j] counts the verify steps that accepted j drafts; lo"
    'okup_hit_share = verify steps / steps","check":"after the clock stops, every'
    " warmup and timed pass must return each output equal to the reference token "
    "for token, and every pass of a side must repeat the acceptance trace of its "
    "first pass; the target and the draft weights must keep their SHA-256 (transf"
    'ormer_lab.model_fingerprint) on every device","draft_model":"spec_decode_eng'
    "ine.ModelDrafter: a seeded, untrained, smaller decoder in its own slot; it p"
    "refills the prompt with the target; a proposal runs the context tokens after"
    " its valid length in one extend pass, then one-token passes, and returns exa"
    'ctly d greedy drafts","engine":"spec_decode_engine.VerifyEngine: one Day 87 '
    "SlotEngine slot of slot_tokens keys and values in each layer; a prefill runs"
    " the prompt; an extend pass runs m tokens of one sequence at their positions"
    ", writes their keys and values and masks every key after each query; the nex"
    't token is the argmax; requests run one after another","load":"os.getloadavg'
    "(): the 1, 5 and 15 minute load averages that uptime prints, read before and"
    ' after the run and before and after each timed pass","lookup":"for each k, t'
    "he n-gram drafter runs again over the reference outputs; a verify step draft"
    "s from the prompt when its first draft token lies in the prompt, else from t"
    "he output; each request kind and source counts its verify steps, drafted tok"
    'ens and accepted tokens","margin":"the smallest lead of a reference token ov'
    "er the largest other logit, from one full forward pass of the CPU model over"
    " each prompt and output; the run stops before its first pass when the lead i"
    "s not above zero; a run returns another token only after a numeric change la"
    'rger than the lead","metrics":"for a request with n output tokens: ttft_ns r'
    "uns from its start to its first token on the host; draft_ns and verify_ns su"
    "m the draft and verify phases of its steps; e2e_ns = ttft_ns + draft_ns + ve"
    "rify_ns; tpot_ns = (draft_ns + verify_ns) // (n - 1); the decode_ns and e2e_"
    "ns of a pass sum those of its requests; each side pools every request of its"
    ' timed passes","mix":"value = low + (the first 8 bytes of SHA-256(f\'{seed}:{'
    "index}:{field}'), a big-endian integer) mod (high - low + 1); request i is r"
    "epetitive when i is even, else distinct; fields prompt_tokens, output_tokens"
    ", unit_tokens (repetitive only) and token-{position}; a token-{position} dra"
    "w in [0, free - 1] picks from the still free vocabulary ids in increasing or"
    "der; a repetitive prompt repeats its unit of unit_tokens distinct ids up to "
    'prompt_tokens; a distinct prompt draws prompt_tokens distinct ids","model":"'
    "for each draft-model side: p = accepted / drafted tokens; iid_tokens_per_ste"
    "p = inference_speculative.SpeculativePlan(k, p).expected_output_tokens_per_t"
    "arget_pass, or 1 when p = 0; draft_cost_per_token = draft_ns / drafted token"
    "s / plain_step_ns; textbook_speedup = iid_tokens_per_step / (1 + k * draft_c"
    "ost_per_token), which assumes that a verify pass costs one plain step; break"
    "_even_acceptance = the smallest i / 1000 whose iid_tokens_per_step reaches t"
    'he measured step_cost, or null","ngram":"a port of _find_longest_matched_ngr'
    "am_and_propose_tokens in vllm/v1/spec_decode/ngram_proposer.py at vLLM commi"
    "t 155488d853a0bc42df227dbfc74005b3fd488e94: over the prompt and the accepted"
    " output, find the longest suffix of prompt_lookup_min to prompt_lookup_max t"
    "okens that also occurs earlier and ends before the last token, keep its earl"
    "iest occurrence, and propose the at most k tokens that follow it, never past"
    ' the context end or max_model_len","reference":"transformer_cache.generate_c'
    "ached(model, prompt, new_tokens=n, top_k=1, seed=0) on the CPU, one request "
    "at a time: plain greedy decoding of the target; every warmup and timed pass "
    'of every side must return each output equal to it token for token","rollback'
    '":"after a step, the target slot keeps the keys and values of the context an'
    "d the accepted drafts, and the draft slot keeps those that the draft model r"
    "an; the rollback moves the valid length only; the next pass writes over the "
    "stale rows before any query can see them, and the mask hides them until then"
    '","rotation":"each side runs its warmup passes first, untimed, in side order'
    "; then repeat r visits the sides in side order shifted by r: side (r + k) mo"
    'd S for k = 0 .. S - 1","speedup":"speedup = median decode_ns of the plain s'
    "ide / median decode_ns of the side on the same device, and e2e_speedup the s"
    "ame with the pass sums of e2e_ns; over all timed passes, plain_step_ns = pla"
    "in decode_ns / plain steps, draft_cost and verify_cost = draft_ns and verify"
    "_ns of the side / (steps * plain_step_ns), step_cost = draft_cost + verify_c"
    'ost and pooled_speedup = tokens_per_step / step_cost","statistics":"nearest '
    "rank: sorted samples[ceil(p * n / 100) - 1] for p in 25, 50, 75 and 90; medi"
    'an is p50 and IQR is p75 - p25; no interpolation","step":"a step drafts d = '
    "min(k, r - 1) tokens or fewer, r the tokens the request still needs; the n-g"
    "ram drafter uses max_model_len = slot_tokens and the prompt_lookup_min and p"
    "rompt_lookup_max of the config; one extend pass of the target runs the last "
    "accepted token and the d drafts; the longest prefix of drafts equal to the t"
    "arget argmax is accepted, then the target token after it; Tensor.tolist() co"
    "pies the drafts and the target tokens to host memory, which waits for the de"
    "vice; the clock reads time.perf_counter_ns() at the request start, after its"
    ' first token, after each draft phase and after each verify phase"},"mix":{"k'
    'inds":{"distinct":2,"repetitive":2},"mix_sha256":"2b5f905a0f4aece06352709913'
    'fce9d653c23682f03974b497b5c2e76fb325ee","output_tokens":63,"prompt_tokens":1'
    '59,"requests":4},"model":{"boundary":"An analytical model with measured inpu'
    "ts. It assumes k drafts in every step and an independent acceptance at the m"
    'easured rate. No clock or device measured these numbers.","rows":[{"acceptan'
    'ce_rate":0.0,"break_even_acceptance":0.832,"draft_cost_per_token":0.22664801'
    '192887776,"draft_tokens":2,"iid_tokens_per_step":1.0,"measured_speedup":0.39'
    '641192999774943,"measured_step_cost":2.522628418387099,"measured_tokens_per_'
    'step":1.0,"side":"cpu-draft-model-k2","textbook_speedup":0.6880910589334118}'
    ',{"acceptance_rate":0.0,"break_even_acceptance":0.715,"draft_cost_per_token"'
    ':0.21360285029812823,"draft_tokens":4,"iid_tokens_per_step":1.0,"measured_sp'
    'eedup":0.3510264508557147,"measured_step_cost":2.84878816841936,"measured_to'
    'kens_per_step":1.0,"side":"cpu-draft-model-k4","textbook_speedup":0.53925466'
    '55811822},{"acceptance_rate":0.0,"break_even_acceptance":0.55,"draft_cost_pe'
    'r_token":0.32590435013849556,"draft_tokens":2,"iid_tokens_per_step":1.0,"mea'
    'sured_speedup":0.5400653554226108,"measured_step_cost":1.8516277520106472,"m'
    'easured_tokens_per_step":1.0,"side":"mps-draft-model-k2","textbook_speedup":'
    '0.6053969807958454},{"acceptance_rate":0.0,"break_even_acceptance":0.633,"dr'
    'aft_cost_per_token":0.25143658739566876,"draft_tokens":4,"iid_tokens_per_ste'
    'p":1.0,"measured_speedup":0.4088859195947148,"measured_step_cost":2.44566993'
    '4027549,"measured_tokens_per_step":1.0,"side":"mps-draft-model-k4","textbook'
    '_speedup":0.49856752834577744}]},"models":{"draft":{"dtype":"float32","model'
    '_sha256":"309175e9c5f5c3d3e27e8192d8bbdf4266cf1c3e8d3073acc00f538b832ef078",'
    '"parameter_count":123840},"target":{"dtype":"float32","model_sha256":"da9176'
    '2c1006857f15b3d6d9c29884632a442254e46708636ad15b8fc7756fda","parameter_count'
    '":3454464}},"percentile_method":"nearest rank: sorted samples[ceil(p * n / 1'
    "00) - 1] for p in 25, 50, 75 and 90; median is p50 and IQR is p75 - p25; no "
    'interpolation","reference":{"min_lead":0.001014113426208496,"outputs":[[11,1'
    "79,301,179,67,4,67,295,53,4,375,322,4,375,322,53,375,375],[259,449,186,125,1"
    "25,125,125,389,125,75,201,129],[322,141,101,322,141,429,59,59,59,59,59,322,1"
    "25,59,59,322,141,429,375],[352,413,486,264,322,174,264,322,361,283,261,264,4"
    '22,332]],"outputs_sha256":"1b2fe0cad5b568810e474cf66ff6643c990744b0a775a0a03'
    '7a0b9196ceb9137"},"report_sha256":"5547f267f86aa0b8341af85714c0a81d5bb0f81c4'
    'b63b064b09d1a21097fced4","run":{"elapsed_ns":4383611500,"max_runtime_ns":120'
    '000000000},"runner":"spec_decode_bench.run_bench","schema_version":1,"sides"'
    ':[{"acceptance":{"all":{"acceptance_rate":null,"accepted_per_verify_step":nu'
    'll,"accepted_tokens":0,"drafted_tokens":0,"histogram":[0],"lookup_hit_share"'
    ':0.0,"mean_acceptance_length":null,"steps":59,"tokens_per_step":1.0,"verify_'
    'steps":0},"distinct":{"acceptance_rate":null,"accepted_per_verify_step":null'
    ',"accepted_tokens":0,"drafted_tokens":0,"histogram":[0],"lookup_hit_share":0'
    '.0,"mean_acceptance_length":null,"steps":24,"tokens_per_step":1.0,"verify_st'
    'eps":0},"repetitive":{"acceptance_rate":null,"accepted_per_verify_step":null'
    ',"accepted_tokens":0,"drafted_tokens":0,"histogram":[0],"lookup_hit_share":0'
    '.0,"mean_acceptance_length":null,"steps":35,"tokens_per_step":1.0,"verify_st'
    'eps":0}},"device":"cpu","draft_tokens":0,"drafter":"none","e2e":{"count":12,'
    '"iqr_ns":1847833,"max_ns":7640583,"median_ns":5931791,"min_ns":4813500,"p25_'
    'ns":5284917,"p75_ns":7132750,"p90_ns":7552209},"pass_decode":{"count":3,"iqr'
    '_ns":1267290,"max_ns":20529499,"median_ns":19295917,"min_ns":19262209,"p25_n'
    's":19262209,"p75_ns":20529499,"p90_ns":20529499},"pass_e2e":{"count":3,"iqr_'
    'ns":1401291,"max_ns":25990041,"median_ns":24613918,"min_ns":24588750,"p25_ns'
    '":24588750,"p75_ns":25990041,"p90_ns":25990041},"passes":[{"load_after":[3.2'
    '9248046875,3.24560546875,2.95751953125],"load_before":[3.29248046875,3.24560'
    '546875,2.95751953125],"position":0,"repeat":0,"times":[[1228042,0,5904708],['
    '1313375,0,3971542],[1448792,0,6191791],[1470333,0,4461458]]},{"load_after":['
    '3.10888671875,3.2080078125,2.94580078125],"load_before":[3.10888671875,3.208'
    '0078125,2.94580078125],"position":9,"repeat":1,"times":[[1208208,0,5553792],'
    '[1218750,0,3594750],[1338375,0,5995417],[1527500,0,4151958]]},{"load_after":'
    '[3.10888671875,3.2080078125,2.94580078125],"load_before":[3.10888671875,3.20'
    '80078125,2.94580078125],"position":8,"repeat":2,"times":[[1216500,0,5458125]'
    ',[1274750,0,3565125],[1495459,0,6056750],[1365000,0,4182209]]}],"side":"cpu-'
    'plain","timed_passes":3,"totals":{"draft_ns":0,"ttft_ns":16105084,"verify_ns'
    '":59087625},"tpot":{"count":12,"iqr_ns":21481,"max_ns":361049,"median_ns":32'
    '6795,"min_ns":319381,"p25_ns":321708,"p75_ns":343189,"p90_ns":347335},"trace'
    '":[{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"drafted":[0,0,0,0,0,0,0,'
    '0,0,0,0,0,0,0,0,0,0]},{"accepted":[0,0,0,0,0,0,0,0,0,0,0],"drafted":[0,0,0,0'
    ',0,0,0,0,0,0,0]},{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"drafted"'
    ':[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]},{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0'
    ',0],"drafted":[0,0,0,0,0,0,0,0,0,0,0,0,0]}],"ttft":{"count":12,"iqr_ns":2300'
    '42,"max_ns":1527500,"median_ns":1313375,"min_ns":1208208,"p25_ns":1218750,"p'
    '75_ns":1448792,"p90_ns":1495459}},{"acceptance":{"all":{"acceptance_rate":0.'
    '0,"accepted_per_verify_step":0.0,"accepted_tokens":0,"drafted_tokens":106,"h'
    'istogram":[55,0,0],"lookup_hit_share":0.9322033898305084,"mean_acceptance_le'
    'ngth":1.0,"steps":59,"tokens_per_step":1.0,"verify_steps":55},"distinct":{"a'
    'cceptance_rate":0.0,"accepted_per_verify_step":0.0,"accepted_tokens":0,"draf'
    'ted_tokens":42,"histogram":[22,0,0],"lookup_hit_share":0.9166666666666666,"m'
    'ean_acceptance_length":1.0,"steps":24,"tokens_per_step":1.0,"verify_steps":2'
    '2},"repetitive":{"acceptance_rate":0.0,"accepted_per_verify_step":0.0,"accep'
    'ted_tokens":0,"drafted_tokens":64,"histogram":[33,0,0],"lookup_hit_share":0.'
    '9428571428571428,"mean_acceptance_length":1.0,"steps":35,"tokens_per_step":1'
    '.0,"verify_steps":33}},"device":"cpu","draft_tokens":2,"drafter":"draft-mode'
    'l","e2e":{"count":12,"iqr_ns":5422750,"max_ns":17972500,"median_ns":13226916'
    ',"min_ns":10078542,"p25_ns":10921125,"p75_ns":16343875,"p90_ns":16616917},"p'
    'ass_decode":{"count":3,"iqr_ns":5380374,"max_ns":52976957,"median_ns":484825'
    '82,"min_ns":47596583,"p25_ns":47596583,"p75_ns":52976957,"p90_ns":52976957},'
    '"pass_e2e":{"count":3,"iqr_ns":5378917,"max_ns":58665749,"median_ns":5510658'
    '4,"min_ns":53286832,"p25_ns":53286832,"p75_ns":58665749,"p90_ns":58665749},"'
    'passes":[{"load_after":[3.29248046875,3.24560546875,2.95751953125],"load_bef'
    'ore":[3.29248046875,3.24560546875,2.95751953125],"position":1,"repeat":0,"ti'
    'mes":[[1231750,2520002,12793456],[1373167,1476250,8071708],[1521375,2513541,'
    '13937584],[1562500,1755872,9908544]]},{"load_after":[3.29248046875,3.2456054'
    '6875,2.95751953125],"load_before":[3.29248046875,3.24560546875,2.95751953125'
    '],"position":0,"repeat":1,"times":[[2205292,2405875,11732708],[1368084,14254'
    '98,7284960],[1525167,2476334,12615416],[1525459,1729332,8812459]]},{"load_af'
    'ter":[3.10888671875,3.2080078125,2.94580078125],"load_before":[3.10888671875'
    ',3.2080078125,2.94580078125],"position":9,"repeat":2,"times":[[1270208,22800'
    "44,11362748],[1367417,1403331,7695585],[1483416,2386583,12149917],[1569208,1"
    '687708,8630667]]}],"side":"cpu-draft-model-k2","timed_passes":3,"totals":{"d'
    'raft_ns":24060370,"ttft_ns":18003043,"verify_ns":124995752},"tpot":{"count":'
    '12,"iqr_ns":65479,"max_ns":913951,"median_ns":827174,"min_ns":791859,"p25_ns'
    '":802517,"p75_ns":867996,"p90_ns":900791},"trace":[{"accepted":[0,0,0,0,0,0,'
    '0,0,0,0,0,0,0,0,0,0,0],"drafted":[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,0]},{"acce'
    'pted":[0,0,0,0,0,0,0,0,0,0,0],"drafted":[2,2,2,2,2,2,2,2,2,1,0]},{"accepted"'
    ':[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"drafted":[2,2,2,2,2,2,2,2,2,2,2,2,2,'
    '2,2,2,1,0]},{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0],"drafted":[2,2,2,2,2,2,2'
    ',2,2,2,2,1,0]}],"ttft":{"count":12,"iqr_ns":158042,"max_ns":2205292,"median_'
    'ns":1483416,"min_ns":1231750,"p25_ns":1367417,"p75_ns":1525459,"p90_ns":1569'
    '208}},{"acceptance":{"all":{"acceptance_rate":0.0,"accepted_per_verify_step"'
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
    't":12,"iqr_ns":6172207,"max_ns":18779750,"median_ns":14438833,"min_ns":11278'
    '000,"p25_ns":11854209,"p75_ns":18026416,"p90_ns":18699542},"pass_decode":{"c'
    'ount":3,"iqr_ns":568458,"max_ns":56350292,"median_ns":56196001,"min_ns":5578'
    '1834,"p25_ns":55781834,"p75_ns":56350292,"p90_ns":56350292},"pass_e2e":{"cou'
    'nt":3,"iqr_ns":699917,"max_ns":62177542,"median_ns":61714792,"min_ns":614776'
    '25,"p25_ns":61477625,"p75_ns":62177542,"p90_ns":62177542},"passes":[{"load_a'
    'fter":[3.29248046875,3.24560546875,2.95751953125],"load_before":[3.292480468'
    '75,3.24560546875,2.95751953125],"position":2,"repeat":0,"times":[[1252458,41'
    "47418,12626540],[1341167,2403000,8110042],[1516000,4342336,12841206],[171762"
    '5,2921834,8957916]]},{"load_after":[3.10888671875,3.2080078125,2.94580078125'
    '],"load_before":[3.29248046875,3.24560546875,2.95751953125],"position":1,"re'
    'peat":1,"times":[[1163125,4211209,12192291],[1355708,2458041,7464251],[14870'
    '00,4429919,12862831],[1512958,3067958,9509501]]},{"load_after":[3.1088867187'
    '5,3.2080078125,2.94580078125],"load_before":[3.10888671875,3.2080078125,2.94'
    '580078125],"position":0,"repeat":2,"times":[[1188458,4108043,11690916],[1363'
    "917,2415834,7858458],[1638541,4339164,12435461],[1504875,3083581,9850377]]}]"
    ',"side":"cpu-draft-model-k4","timed_passes":3,"totals":{"draft_ns":41928337,'
    '"ttft_ns":17041832,"verify_ns":126399790},"tpot":{"count":12,"iqr_ns":35561,'
    '"max_ns":994919,"median_ns":954641,"min_ns":902026,"p25_ns":929350,"p75_ns":'
    '964911,"p90_ns":986703},"trace":[{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,'
    '0,0],"drafted":[4,4,4,4,4,4,4,4,4,4,4,4,4,3,2,1,0]},{"accepted":[0,0,0,0,0,0'
    ',0,0,0,0,0],"drafted":[4,4,4,4,4,4,4,3,2,1,0]},{"accepted":[0,0,0,0,0,0,0,0,'
    '0,0,0,0,0,0,0,0,0,0],"drafted":[4,4,4,4,4,4,4,4,4,4,4,4,4,4,3,2,1,0]},{"acce'
    'pted":[0,0,0,0,0,0,0,0,0,0,0,0,0],"drafted":[4,4,4,4,4,4,4,4,4,3,2,1,0]}],"t'
    'tft":{"count":12,"iqr_ns":260500,"max_ns":1717625,"median_ns":1363917,"min_n'
    's":1163125,"p25_ns":1252458,"p75_ns":1512958,"p90_ns":1638541}},{"acceptance'
    '":{"all":{"acceptance_rate":0.2413793103448276,"accepted_per_verify_step":0.'
    '3888888888888889,"accepted_tokens":7,"drafted_tokens":29,"histogram":[11,7,0'
    '],"lookup_hit_share":0.34615384615384615,"mean_acceptance_length":1.38888888'
    '88888888,"steps":52,"tokens_per_step":1.1346153846153846,"verify_steps":18},'
    '"distinct":{"acceptance_rate":0.2857142857142857,"accepted_per_verify_step":'
    '0.4,"accepted_tokens":2,"drafted_tokens":7,"histogram":[3,2,0],"lookup_hit_s'
    'hare":0.22727272727272727,"mean_acceptance_length":1.4,"steps":22,"tokens_pe'
    'r_step":1.0909090909090908,"verify_steps":5},"repetitive":{"acceptance_rate"'
    ':0.22727272727272727,"accepted_per_verify_step":0.38461538461538464,"accepte'
    'd_tokens":5,"drafted_tokens":22,"histogram":[8,5,0],"lookup_hit_share":0.433'
    '33333333333335,"mean_acceptance_length":1.3846153846153846,"steps":30,"token'
    's_per_step":1.1666666666666667,"verify_steps":13}},"device":"cpu","draft_tok'
    'ens":2,"drafter":"ngram","e2e":{"count":12,"iqr_ns":2998084,"max_ns":9479542'
    ',"median_ns":6611208,"min_ns":5552500,"p25_ns":6009958,"p75_ns":9008042,"p90'
    '_ns":9409667},"pass_decode":{"count":3,"iqr_ns":1874041,"max_ns":25988083,"m'
    'edian_ns":25793001,"min_ns":24114042,"p25_ns":24114042,"p75_ns":25988083,"p9'
    '0_ns":25988083},"pass_e2e":{"count":3,"iqr_ns":2100998,"max_ns":31233749,"me'
    'dian_ns":30837710,"min_ns":29132751,"p25_ns":29132751,"p75_ns":31233749,"p90'
    '_ns":31233749},"passes":[{"load_after":[3.29248046875,3.24560546875,2.957519'
    '53125],"load_before":[3.29248046875,3.24560546875,2.95751953125],"position":'
    '3,"repeat":0,"times":[[1054208,43334,7384250],[1201917,26000,4324583],[13629'
    '59,44541,7600542],[1399625,33792,4657000]]},{"load_after":[3.10888671875,3.2'
    '080078125,2.94580078125],"load_before":[3.10888671875,3.2080078125,2.9458007'
    '8125],"position":2,"repeat":1,"times":[[1024625,48792,7917583],[1217459,2716'
    '8,4714332],[1418625,51419,8009498],[1384000,45250,4978959]]},{"load_after":['
    '3.10888671875,3.2080078125,2.94580078125],"load_before":[3.10888671875,3.208'
    '0078125,2.94580078125],"position":1,"repeat":2,"times":[[1091750,49252,82686'
    "65],[1305125,30127,4674706],[1369291,59209,7774416],[1479500,39834,5091874]]"
    '}],"side":"cpu-ngram-k2","timed_passes":3,"totals":{"draft_ns":498718,"ttft_'
    'ns":15309084,"verify_ns":75396408},"tpot":{"count":12,"iqr_ns":42170,"max_ns'
    '":489289,"median_ns":427712,"min_ns":360830,"p25_ns":394746,"p75_ns":436916,'
    '"p90_ns":468610},"trace":[{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0],"dra'
    'fted":[0,0,0,2,0,0,2,0,0,2,0,0,2,2,1,0]},{"accepted":[0,0,0,0,1,0,0,0,0,0],"'
    'drafted":[0,0,0,0,1,1,0,2,0,0]},{"accepted":[0,0,0,1,0,0,1,1,0,0,1,0,0,0],"d'
    'rafted":[0,0,0,2,0,0,1,1,2,0,2,2,1,0]},{"accepted":[0,0,0,0,0,0,1,0,0,0,0,0]'
    ',"drafted":[0,0,0,0,0,0,2,0,0,0,1,0]}],"ttft":{"count":12,"iqr_ns":292250,"m'
    'ax_ns":1479500,"median_ns":1305125,"min_ns":1024625,"p25_ns":1091750,"p75_ns'
    '":1384000,"p90_ns":1418625}},{"acceptance":{"all":{"acceptance_rate":0.175,"'
    'accepted_per_verify_step":0.3888888888888889,"accepted_tokens":7,"drafted_to'
    'kens":40,"histogram":[11,7,0,0,0],"lookup_hit_share":0.34615384615384615,"me'
    'an_acceptance_length":1.3888888888888888,"steps":52,"tokens_per_step":1.1346'
    '153846153846,"verify_steps":18},"distinct":{"acceptance_rate":0.25,"accepted'
    '_per_verify_step":0.4,"accepted_tokens":2,"drafted_tokens":8,"histogram":[3,'
    '2,0,0,0],"lookup_hit_share":0.22727272727272727,"mean_acceptance_length":1.4'
    ',"steps":22,"tokens_per_step":1.0909090909090908,"verify_steps":5},"repetiti'
    've":{"acceptance_rate":0.15625,"accepted_per_verify_step":0.3846153846153846'
    '4,"accepted_tokens":5,"drafted_tokens":32,"histogram":[8,5,0,0,0],"lookup_hi'
    't_share":0.43333333333333335,"mean_acceptance_length":1.3846153846153846,"st'
    'eps":30,"tokens_per_step":1.1666666666666667,"verify_steps":13}},"device":"c'
    'pu","draft_tokens":4,"drafter":"ngram","e2e":{"count":12,"iqr_ns":2965501,"m'
    'ax_ns":9802083,"median_ns":6375542,"min_ns":5555167,"p25_ns":6130833,"p75_ns'
    '":9096334,"p90_ns":9702708},"pass_decode":{"count":3,"iqr_ns":1949834,"max_n'
    's":26103251,"median_ns":26003500,"min_ns":24153417,"p25_ns":24153417,"p75_ns'
    '":26103251,"p90_ns":26103251},"pass_e2e":{"count":3,"iqr_ns":2296539,"max_ns'
    '":31454499,"median_ns":31249376,"min_ns":29157960,"p25_ns":29157960,"p75_ns"'
    ':31454499,"p90_ns":31454499},"passes":[{"load_after":[3.29248046875,3.245605'
    '46875,2.95751953125],"load_before":[3.29248046875,3.24560546875,2.9575195312'
    '5],"position":4,"repeat":0,"times":[[1044917,41041,7443209],[1232250,25709,4'
    '297208],[1344584,44123,7546710],[1382792,34875,4720542]]},{"load_after":[3.1'
    '0888671875,3.2080078125,2.94580078125],"load_before":[3.10888671875,3.208007'
    '8125,2.94580078125],"position":3,"repeat":1,"times":[[1059167,45497,7991670]'
    ",[1219792,28750,4726875],[1455416,60835,8285832],[1411750,38039,4925753]]},{"
    '"load_after":[3.10888671875,3.2080078125,2.94580078125],"load_before":[3.108'
    '88671875,3.2080078125,2.94580078125],"position":2,"repeat":2,"times":[[14105'
    "41,45915,8246252],[1234333,29206,4867294],[1414750,47375,7873458],[1391375,3"
    '6585,4857415]]}],"side":"cpu-ngram-k4","timed_passes":3,"totals":{"draft_ns"'
    ':477950,"ttft_ns":15601667,"verify_ns":75782218},"tpot":{"count":12,"iqr_ns"'
    ':63306,"max_ns":487774,"median_ns":432329,"min_ns":365801,"p25_ns":381830,"p'
    '75_ns":445136,"p90_ns":472774},"trace":[{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0'
    ',0,1,0,0],"drafted":[0,0,0,2,0,0,2,0,0,4,0,0,4,3,1,0]},{"accepted":[0,0,0,0,'
    '1,0,0,0,0,0],"drafted":[0,0,0,0,1,1,0,2,0,0]},{"accepted":[0,0,0,1,0,0,1,1,0'
    ',0,1,0,0,0],"drafted":[0,0,0,3,0,0,1,1,4,0,4,2,1,0]},{"accepted":[0,0,0,0,0,'
    '0,1,0,0,0,0,0],"drafted":[0,0,0,0,0,0,3,0,0,0,1,0]}],"ttft":{"count":12,"iqr'
    '_ns":190749,"max_ns":1455416,"median_ns":1344584,"min_ns":1044917,"p25_ns":1'
    '219792,"p75_ns":1410541,"p90_ns":1414750}},{"acceptance":{"all":{"acceptance'
    '_rate":null,"accepted_per_verify_step":null,"accepted_tokens":0,"drafted_tok'
    'ens":0,"histogram":[0],"lookup_hit_share":0.0,"mean_acceptance_length":null,'
    '"steps":59,"tokens_per_step":1.0,"verify_steps":0},"distinct":{"acceptance_r'
    'ate":null,"accepted_per_verify_step":null,"accepted_tokens":0,"drafted_token'
    's":0,"histogram":[0],"lookup_hit_share":0.0,"mean_acceptance_length":null,"s'
    'teps":24,"tokens_per_step":1.0,"verify_steps":0},"repetitive":{"acceptance_r'
    'ate":null,"accepted_per_verify_step":null,"accepted_tokens":0,"drafted_token'
    's":0,"histogram":[0],"lookup_hit_share":0.0,"mean_acceptance_length":null,"s'
    'teps":35,"tokens_per_step":1.0,"verify_steps":0}},"device":"mps","draft_toke'
    'ns":0,"drafter":"none","e2e":{"count":12,"iqr_ns":12397791,"max_ns":39051333'
    ',"median_ns":21331458,"min_ns":15343334,"p25_ns":17922292,"p75_ns":30320083,'
    '"p90_ns":38355333},"pass_decode":{"count":3,"iqr_ns":1866208,"max_ns":831021'
    '25,"median_ns":81570209,"min_ns":81235917,"p25_ns":81235917,"p75_ns":8310212'
    '5,"p90_ns":83102125},"pass_e2e":{"count":3,"iqr_ns":12068206,"max_ns":107347'
    '290,"median_ns":101359501,"min_ns":95279084,"p25_ns":95279084,"p75_ns":10734'
    '7290,"p90_ns":107347290},"passes":[{"load_after":[3.29248046875,3.2456054687'
    '5,2.95751953125],"load_before":[3.29248046875,3.24560546875,2.95751953125],"'
    'position":5,"repeat":0,"times":[[6576291,0,28981625],[7912542,0,13418916],[5'
    '294541,0,25025542],[4461791,0,15676042]]},{"load_after":[3.10888671875,3.208'
    '0078125,2.94580078125],"load_before":[3.10888671875,3.2080078125,2.945800781'
    '25],"position":4,"repeat":1,"times":[[6540875,0,32510458],[2693542,0,1264979'
    '2],[2272458,0,21148375],[2202000,0,15261584]]},{"load_after":[3.10888671875,'
    '3.2080078125,2.94580078125],"load_before":[3.10888671875,3.2080078125,2.9458'
    '0078125],"position":3,"repeat":2,"times":[[7344500,0,31010833],[4566292,0,13'
    '356000],[4124000,0,21391542],[4088792,0,15477542]]}],"side":"mps-plain","tim'
    'ed_passes":3,"totals":{"draft_ns":0,"ttft_ns":58077624,"verify_ns":245908251'
    '},"tpot":{"count":12,"iqr_ns":215398,"max_ns":1912379,"median_ns":1205849,"m'
    'in_ns":1149981,"p25_ns":1174909,"p75_ns":1390307,"p90_ns":1824166},"trace":['
    '{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"drafted":[0,0,0,0,0,0,0,0,0'
    ',0,0,0,0,0,0,0,0]},{"accepted":[0,0,0,0,0,0,0,0,0,0,0],"drafted":[0,0,0,0,0,'
    '0,0,0,0,0,0]},{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"drafted":[0'
    ',0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]},{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0]'
    ',"drafted":[0,0,0,0,0,0,0,0,0,0,0,0,0]}],"ttft":{"count":12,"iqr_ns":3847333'
    ',"max_ns":7912542,"median_ns":4461791,"min_ns":2202000,"p25_ns":2693542,"p75'
    '_ns":6540875,"p90_ns":7344500}},{"acceptance":{"all":{"acceptance_rate":0.0,'
    '"accepted_per_verify_step":0.0,"accepted_tokens":0,"drafted_tokens":106,"his'
    'togram":[55,0,0],"lookup_hit_share":0.9322033898305084,"mean_acceptance_leng'
    'th":1.0,"steps":59,"tokens_per_step":1.0,"verify_steps":55},"distinct":{"acc'
    'eptance_rate":0.0,"accepted_per_verify_step":0.0,"accepted_tokens":0,"drafte'
    'd_tokens":42,"histogram":[22,0,0],"lookup_hit_share":0.9166666666666666,"mea'
    'n_acceptance_length":1.0,"steps":24,"tokens_per_step":1.0,"verify_steps":22}'
    ',"repetitive":{"acceptance_rate":0.0,"accepted_per_verify_step":0.0,"accepte'
    'd_tokens":0,"drafted_tokens":64,"histogram":[33,0,0],"lookup_hit_share":0.94'
    '28571428571428,"mean_acceptance_length":1.0,"steps":35,"tokens_per_step":1.0'
    ',"verify_steps":33}},"device":"mps","draft_tokens":2,"drafter":"draft-model"'
    ',"e2e":{"count":12,"iqr_ns":14166292,"max_ns":56312958,"median_ns":46656959,'
    '"min_ns":30991167,"p25_ns":35761625,"p75_ns":49927917,"p90_ns":52428333},"pa'
    'ss_decode":{"count":3,"iqr_ns":10781253,"max_ns":158564877,"median_ns":14898'
    '2041,"min_ns":147783624,"p25_ns":147783624,"p75_ns":158564877,"p90_ns":15856'
    '4877},"pass_e2e":{"count":3,"iqr_ns":11195751,"max_ns":185504793,"median_ns"'
    ':175494083,"min_ns":174309042,"p25_ns":174309042,"p75_ns":185504793,"p90_ns"'
    ':185504793},"passes":[{"load_after":[3.29248046875,3.24560546875,2.957519531'
    '25],"load_before":[3.29248046875,3.24560546875,2.95751953125],"position":6,"'
    'repeat":0,"times":[[5087250,15134168,30124624],[6113917,8096957,20780834],[6'
    '550084,13364670,26742205],[7575750,11180872,23557711]]},{"load_after":[3.108'
    '88671875,3.2080078125,2.94580078125],"load_before":[3.10888671875,3.20800781'
    '25,2.94580078125],"position":5,"repeat":1,"times":[[6133875,15094418,3120004'
    "0],[6542417,8190664,16258086],[8084833,15490250,32737875],[6949334,9214832,1"
    '9597459]]},{"load_after":[3.10888671875,3.2080078125,2.94580078125],"load_be'
    'fore":[3.10888671875,3.2080078125,2.94580078125],"position":4,"repeat":2,"ti'
    'mes":[[5499375,13488747,30939795],[6945541,10400374,29324085],[7655875,13854'
    '711,27983373],[6839125,10474291,22099501]]}],"side":"mps-draft-model-k2","ti'
    'med_passes":3,"totals":{"draft_ns":143984954,"ttft_ns":79977376,"verify_ns":'
    '311345588},"tpot":{"count":12,"iqr_ns":444039,"max_ns":3611314,"median_ns":2'
    '613443,"min_ns":2216330,"p25_ns":2228159,"p75_ns":2672198,"p90_ns":2723203},'
    '"trace":[{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"drafted":[2,2,2,2,'
    '2,2,2,2,2,2,2,2,2,2,2,1,0]},{"accepted":[0,0,0,0,0,0,0,0,0,0,0],"drafted":[2'
    ',2,2,2,2,2,2,2,2,1,0]},{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"dr'
    'afted":[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,0]},{"accepted":[0,0,0,0,0,0,0,0,0'
    ',0,0,0,0],"drafted":[2,2,2,2,2,2,2,2,2,2,2,1,0]}],"ttft":{"count":12,"iqr_ns'
    '":835417,"max_ns":8084833,"median_ns":6550084,"min_ns":5087250,"p25_ns":6113'
    '917,"p75_ns":6949334,"p90_ns":7655875}},{"acceptance":{"all":{"acceptance_ra'
    'te":0.0,"accepted_per_verify_step":0.0,"accepted_tokens":0,"drafted_tokens":'
    '196,"histogram":[55,0,0,0,0],"lookup_hit_share":0.9322033898305084,"mean_acc'
    'eptance_length":1.0,"steps":59,"tokens_per_step":1.0,"verify_steps":55},"dis'
    'tinct":{"acceptance_rate":0.0,"accepted_per_verify_step":0.0,"accepted_token'
    's":0,"drafted_tokens":76,"histogram":[22,0,0,0,0],"lookup_hit_share":0.91666'
    '66666666666,"mean_acceptance_length":1.0,"steps":24,"tokens_per_step":1.0,"v'
    'erify_steps":22},"repetitive":{"acceptance_rate":0.0,"accepted_per_verify_st'
    'ep":0.0,"accepted_tokens":0,"drafted_tokens":120,"histogram":[33,0,0,0,0],"l'
    'ookup_hit_share":0.9428571428571428,"mean_acceptance_length":1.0,"steps":35,'
    '"tokens_per_step":1.0,"verify_steps":33}},"device":"mps","draft_tokens":4,"d'
    'rafter":"draft-model","e2e":{"count":12,"iqr_ns":16975583,"max_ns":67333875,'
    '"median_ns":51965625,"min_ns":43218834,"p25_ns":47920125,"p75_ns":64895708,"'
    'p90_ns":66571833},"pass_decode":{"count":3,"iqr_ns":4725249,"max_ns":2023460'
    '00,"median_ns":201443665,"min_ns":197620751,"p25_ns":197620751,"p75_ns":2023'
    '46000,"p90_ns":202346000},"pass_e2e":{"count":3,"iqr_ns":5618374,"max_ns":22'
    '9828875,"median_ns":227208208,"min_ns":224210501,"p25_ns":224210501,"p75_ns"'
    ':229828875,"p90_ns":229828875},"passes":[{"load_after":[3.29248046875,3.2456'
    '0546875,2.95751953125],"load_before":[3.29248046875,3.24560546875,2.95751953'
    '125],"position":7,"repeat":0,"times":[[7084125,20917543,35408207],[6130500,1'
    "1522375,25565959],[6419250,19867624,39329293],[6955875,15340207,29669543]]},"
    '{"load_after":[3.10888671875,3.2080078125,2.94580078125],"load_before":[3.10'
    '888671875,3.2080078125,2.94580078125],"position":6,"repeat":1,"times":[[7215'
    "459,19361124,36787917],[7281291,12514208,28124626],[6777208,22705419,3785124"
    '8],[6208917,15599082,29402376]]},{"load_after":[3.10888671875,3.2080078125,2'
    '.94580078125],"load_before":[3.10888671875,3.2080078125,2.94580078125],"posi'
    'tion":5,"repeat":2,"times":[[6955292,21067959,36872457],[6320917,12176002,29'
    '069998],[6104750,19896916,40570167],[6383584,14433998,27356168]]}],"side":"m'
    'ps-draft-model-k4","timed_passes":3,"totals":{"draft_ns":205402457,"ttft_ns"'
    ':79837168,"verify_ns":396007959},"tpot":{"count":12,"iqr_ns":158766,"max_ns"'
    ':3749636,"median_ns":3364259,"min_ns":3214628,"p25_ns":3302884,"p75_ns":3461'
    '650,"p90_ns":3694439},"trace":[{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,'
    '0],"drafted":[4,4,4,4,4,4,4,4,4,4,4,4,4,3,2,1,0]},{"accepted":[0,0,0,0,0,0,0'
    ',0,0,0,0],"drafted":[4,4,4,4,4,4,4,3,2,1,0]},{"accepted":[0,0,0,0,0,0,0,0,0,'
    '0,0,0,0,0,0,0,0,0],"drafted":[4,4,4,4,4,4,4,4,4,4,4,4,4,4,3,2,1,0]},{"accept'
    'ed":[0,0,0,0,0,0,0,0,0,0,0,0,0],"drafted":[4,4,4,4,4,4,4,4,4,3,2,1,0]}],"ttf'
    't":{"count":12,"iqr_ns":746958,"max_ns":7281291,"median_ns":6419250,"min_ns"'
    ':6104750,"p25_ns":6208917,"p75_ns":6955875,"p90_ns":7215459}},{"acceptance":'
    '{"all":{"acceptance_rate":0.2413793103448276,"accepted_per_verify_step":0.38'
    '88888888888889,"accepted_tokens":7,"drafted_tokens":29,"histogram":[11,7,0],'
    '"lookup_hit_share":0.34615384615384615,"mean_acceptance_length":1.3888888888'
    '888888,"steps":52,"tokens_per_step":1.1346153846153846,"verify_steps":18},"d'
    'istinct":{"acceptance_rate":0.2857142857142857,"accepted_per_verify_step":0.'
    '4,"accepted_tokens":2,"drafted_tokens":7,"histogram":[3,2,0],"lookup_hit_sha'
    're":0.22727272727272727,"mean_acceptance_length":1.4,"steps":22,"tokens_per_'
    'step":1.0909090909090908,"verify_steps":5},"repetitive":{"acceptance_rate":0'
    '.22727272727272727,"accepted_per_verify_step":0.38461538461538464,"accepted_'
    'tokens":5,"drafted_tokens":22,"histogram":[8,5,0],"lookup_hit_share":0.43333'
    '333333333335,"mean_acceptance_length":1.3846153846153846,"steps":30,"tokens_'
    'per_step":1.1666666666666667,"verify_steps":13}},"device":"mps","draft_token'
    's":2,"drafter":"ngram","e2e":{"count":12,"iqr_ns":6503958,"max_ns":25744333,'
    '"median_ns":22201041,"min_ns":17048500,"p25_ns":17238625,"p75_ns":23742583,"'
    'p90_ns":25122042},"pass_decode":{"count":3,"iqr_ns":4495626,"max_ns":7192070'
    '8,"median_ns":68486667,"min_ns":67425082,"p25_ns":67425082,"p75_ns":71920708'
    ',"p90_ns":71920708},"pass_e2e":{"count":3,"iqr_ns":6168874,"max_ns":88926582'
    ',"median_ns":84343166,"min_ns":82757708,"p25_ns":82757708,"p75_ns":88926582,'
    '"p90_ns":88926582},"passes":[{"load_after":[3.29248046875,3.24560546875,2.95'
    '751953125],"load_before":[3.29248046875,3.24560546875,2.95751953125],"positi'
    'on":8,"repeat":0,"times":[[3893583,61462,21789288],[4034833,32708,13171084],'
    '[4040000,56791,19645792],[5037458,42125,17121458]]},{"load_after":[3.1088867'
    '1875,3.2080078125,2.94580078125],"load_before":[3.10888671875,3.2080078125,2'
    '.94580078125],"position":7,"repeat":1,"times":[[3863625,62045,21196372],[398'
    '8084,33624,13026792],[3833500,56959,18804957],[3647417,41290,14203043]]},{"l'
    'oad_after":[3.10888671875,3.2080078125,2.94580078125],"load_before":[3.10888'
    '671875,3.2080078125,2.94580078125],"position":6,"repeat":2,"times":[[3833916'
    ",62459,20202208],[3835750,33708,13207292],[4094750,55208,18858834],[4092083,"
    '42456,16024502]]}],"side":"mps-ngram-k2","timed_passes":3,"totals":{"draft_n'
    's":580835,"ttft_ns":48194999,"verify_ns":207251622},"tpot":{"count":12,"iqr_'
    'ns":141332,"max_ns":1320275,"median_ns":1192039,"min_ns":1047884,"p25_ns":10'
    '94587,"p75_ns":1235919,"p90_ns":1285338},"trace":[{"accepted":[0,0,0,0,0,0,0'
    ',0,0,0,0,0,0,1,0,0],"drafted":[0,0,0,2,0,0,2,0,0,2,0,0,2,2,1,0]},{"accepted"'
    ':[0,0,0,0,1,0,0,0,0,0],"drafted":[0,0,0,0,1,1,0,2,0,0]},{"accepted":[0,0,0,1'
    ',0,0,1,1,0,0,1,0,0,0],"drafted":[0,0,0,2,0,0,1,1,2,0,2,2,1,0]},{"accepted":['
    '0,0,0,0,0,0,1,0,0,0,0,0],"drafted":[0,0,0,0,0,0,2,0,0,0,1,0]}],"ttft":{"coun'
    't":12,"iqr_ns":206084,"max_ns":5037458,"median_ns":3893583,"min_ns":3647417,'
    '"p25_ns":3833916,"p75_ns":4040000,"p90_ns":4094750}},{"acceptance":{"all":{"'
    'acceptance_rate":0.175,"accepted_per_verify_step":0.3888888888888889,"accept'
    'ed_tokens":7,"drafted_tokens":40,"histogram":[11,7,0,0,0],"lookup_hit_share"'
    ':0.34615384615384615,"mean_acceptance_length":1.3888888888888888,"steps":52,'
    '"tokens_per_step":1.1346153846153846,"verify_steps":18},"distinct":{"accepta'
    'nce_rate":0.25,"accepted_per_verify_step":0.4,"accepted_tokens":2,"drafted_t'
    'okens":8,"histogram":[3,2,0,0,0],"lookup_hit_share":0.22727272727272727,"mea'
    'n_acceptance_length":1.4,"steps":22,"tokens_per_step":1.0909090909090908,"ve'
    'rify_steps":5},"repetitive":{"acceptance_rate":0.15625,"accepted_per_verify_'
    'step":0.38461538461538464,"accepted_tokens":5,"drafted_tokens":32,"histogram'
    '":[8,5,0,0,0],"lookup_hit_share":0.43333333333333335,"mean_acceptance_length'
    '":1.3846153846153846,"steps":30,"tokens_per_step":1.1666666666666667,"verify'
    '_steps":13}},"device":"mps","draft_tokens":4,"drafter":"ngram","e2e":{"count'
    '":12,"iqr_ns":8986333,"max_ns":30927083,"median_ns":22292125,"min_ns":166510'
    '84,"p25_ns":17204792,"p75_ns":26191125,"p90_ns":30905208},"pass_decode":{"co'
    'unt":3,"iqr_ns":5788585,"max_ns":80365418,"median_ns":77607625,"min_ns":7457'
    '6833,"p25_ns":74576833,"p75_ns":80365418,"p90_ns":80365418},"pass_e2e":{"cou'
    'nt":3,"iqr_ns":9589708,"max_ns":97408583,"median_ns":89807916,"min_ns":87818'
    '875,"p25_ns":87818875,"p75_ns":97408583,"p90_ns":97408583},"passes":[{"load_'
    'after":[3.29248046875,3.24560546875,2.95751953125],"load_before":[3.29248046'
    '875,3.24560546875,2.95751953125],"position":9,"repeat":0,"times":[[2238583,5'
    "4832,28633668],[4079875,46294,12524915],[5533791,67458,20589876],[5190916,54"
    '917,18393458]]},{"load_after":[3.10888671875,3.2080078125,2.94580078125],"lo'
    'ad_before":[3.10888671875,3.2080078125,2.94580078125],"position":8,"repeat":'
    '1,"times":[[2012667,54081,28838460],[2540334,33292,14631166],[2966833,56455,'
    '19268837],[2691416,40794,14684540]]},{"load_after":[3.10888671875,3.20800781'
    '25,2.94580078125],"load_before":[3.10888671875,3.2080078125,2.94580078125],"'
    'position":7,"repeat":2,"times":[[2146042,54292,27435583],[3571125,34291,1311'
    '2751],[5622416,54750,19695250],[3891500,43584,14146332]]}],"side":"mps-ngram'
    '-k4","timed_passes":3,"totals":{"draft_ns":595040,"ttft_ns":42485498,"verify'
    '_ns":231954836},"tpot":{"count":12,"iqr_ns":321883,"max_ns":1699561,"median_'
    'ns":1147629,"min_ns":1073627,"p25_ns":1097222,"p75_ns":1419105,"p90_ns":1687'
    '558},"trace":[{"accepted":[0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0],"drafted":[0,0,0'
    ',2,0,0,2,0,0,4,0,0,4,3,1,0]},{"accepted":[0,0,0,0,1,0,0,0,0,0],"drafted":[0,'
    '0,0,0,1,1,0,2,0,0]},{"accepted":[0,0,0,1,0,0,1,1,0,0,1,0,0,0],"drafted":[0,0'
    ',0,3,0,0,1,1,4,0,4,2,1,0]},{"accepted":[0,0,0,0,0,0,1,0,0,0,0,0],"drafted":['
    '0,0,0,0,0,0,3,0,0,0,1,0]}],"ttft":{"count":12,"iqr_ns":1841292,"max_ns":5622'
    '416,"median_ns":2966833,"min_ns":2012667,"p25_ns":2238583,"p75_ns":4079875,"'
    'p90_ns":5533791}}],"speedups":[{"draft_cost":0.40719812312645837,"e2e_speedu'
    'p":0.44666020307119747,"plain_side":"cpu-plain","plain_step_ns":333828.38983'
    '05085,"pooled_speedup":0.39641192999774943,"side":"cpu-draft-model-k2","spee'
    'dup":0.3979968929872588,"step_cost":2.522628418387099,"tokens_per_step":1.0,'
    '"verify_cost":2.1154302952606403},{"draft_cost":0.7095959094649683,"e2e_spee'
    'dup":0.3988333623485274,"plain_side":"cpu-plain","plain_step_ns":333828.3898'
    '305085,"pooled_speedup":0.3510264508557147,"side":"cpu-draft-model-k4","spee'
    'dup":0.3433681517658169,"step_cost":2.84878816841936,"tokens_per_step":1.0,"'
    'verify_cost":2.1391922589543917},{"draft_cost":0.00957650803166679,"e2e_spee'
    'dup":0.7981759345943652,"plain_side":"cpu-plain","plain_step_ns":333828.3898'
    '305085,"pooled_speedup":0.7785430779836903,"side":"cpu-ngram-k2","speedup":0'
    '.7481067053810451,"step_cost":1.457357231347902,"tokens_per_step":1.13461538'
    '46153846,"verify_cost":1.4477807233162352},{"draft_cost":0.00917771569050072'
    '7,"e2e_speedup":0.787661104016925,"plain_side":"cpu-plain","plain_step_ns":3'
    '33828.3898305085,"pooled_speedup":0.7748163497358149,"side":"cpu-ngram-k4","'
    'speedup":0.7420507623973696,"step_cost":1.4643668593238237,"tokens_per_step"'
    ':1.1346153846153846,"verify_cost":1.4551891436333229},{"draft_cost":0.585523'
    '069740348,"e2e_speedup":0.5775664869567141,"plain_side":"mps-plain","plain_s'
    'tep_ns":1389312.152542373,"pooled_speedup":0.5400653554226108,"side":"mps-dr'
    'aft-model-k2","speedup":0.5475170594555084,"step_cost":1.8516277520106472,"t'
    'okens_per_step":1.0,"verify_cost":1.2661046822702993},{"draft_cost":0.835280'
    '8666025606,"e2e_speedup":0.44610844780748415,"plain_side":"mps-plain","plain'
    '_step_ns":1389312.152542373,"pooled_speedup":0.4088859195947148,"side":"mps-'
    'draft-model-k4","speedup":0.4049281420689005,"step_cost":2.445669934027549,"'
    'tokens_per_step":1.0,"verify_cost":1.6103890674249886},{"draft_cost":0.00267'
    '99602056584793,"e2e_speedup":1.2017512005655562,"plain_side":"mps-plain","pl'
    'ain_step_ns":1389312.152542373,"pooled_speedup":1.1832042720834504,"side":"m'
    'ps-ngram-k2","speedup":1.1910377971817492,"step_cost":0.9589344894922431,"to'
    'kens_per_step":1.1346153846153846,"verify_cost":0.9562545292865846},{"draft_'
    'cost":0.0027455017703392898,"e2e_speedup":1.1286254654879198,"plain_side":"m'
    'ps-plain","plain_step_ns":1389312.152542373,"pooled_speedup":1.0574430536355'
    '135,"side":"mps-ngram-k4","speedup":1.0510592097103861,"step_cost":1.0729801'
    '294873997,"tokens_per_step":1.1346153846153846,"verify_cost":1.0702346277170'
    '605}],"summary":{"checked_passes":40,"devices":["cpu","mps"],"label":"host-s'
    'pecific in-process speculative decoding measurement","load_average_after":[3'
    '.10888671875,3.2080078125,2.94580078125],"load_average_before":[3.2924804687'
    '5,3.24560546875,2.95751953125],"measured":true,"mismatched_passes":0,"rows":'
    '[{"acceptance_rate":null,"device":"cpu","draft_tokens":0,"drafter":"none","e'
    '2e_median_ns":5931791,"e2e_p90_ns":7552209,"load_average_first_pass":[3.2924'
    '8046875,3.24560546875,2.95751953125],"load_average_last_pass":[3.10888671875'
    ',3.2080078125,2.94580078125],"mean_acceptance_length":null,"side":"cpu-plain'
    '","speedup":null,"tpot_median_ns":326795,"tpot_p90_ns":347335,"ttft_median_n'
    's":1313375},{"acceptance_rate":0.0,"device":"cpu","draft_tokens":2,"drafter"'
    ':"draft-model","e2e_median_ns":13226916,"e2e_p90_ns":16616917,"load_average_'
    'first_pass":[3.29248046875,3.24560546875,2.95751953125],"load_average_last_p'
    'ass":[3.10888671875,3.2080078125,2.94580078125],"mean_acceptance_length":1.0'
    ',"side":"cpu-draft-model-k2","speedup":0.3979968929872588,"tpot_median_ns":8'
    '27174,"tpot_p90_ns":900791,"ttft_median_ns":1483416},{"acceptance_rate":0.0,'
    '"device":"cpu","draft_tokens":4,"drafter":"draft-model","e2e_median_ns":1443'
    '8833,"e2e_p90_ns":18699542,"load_average_first_pass":[3.29248046875,3.245605'
    '46875,2.95751953125],"load_average_last_pass":[3.10888671875,3.2080078125,2.'
    '94580078125],"mean_acceptance_length":1.0,"side":"cpu-draft-model-k4","speed'
    'up":0.3433681517658169,"tpot_median_ns":954641,"tpot_p90_ns":986703,"ttft_me'
    'dian_ns":1363917},{"acceptance_rate":0.2413793103448276,"device":"cpu","draf'
    't_tokens":2,"drafter":"ngram","e2e_median_ns":6611208,"e2e_p90_ns":9409667,"'
    'load_average_first_pass":[3.29248046875,3.24560546875,2.95751953125],"load_a'
    'verage_last_pass":[3.10888671875,3.2080078125,2.94580078125],"mean_acceptanc'
    'e_length":1.3888888888888888,"side":"cpu-ngram-k2","speedup":0.7481067053810'
    '451,"tpot_median_ns":427712,"tpot_p90_ns":468610,"ttft_median_ns":1305125},{'
    '"acceptance_rate":0.175,"device":"cpu","draft_tokens":4,"drafter":"ngram","e'
    '2e_median_ns":6375542,"e2e_p90_ns":9702708,"load_average_first_pass":[3.2924'
    '8046875,3.24560546875,2.95751953125],"load_average_last_pass":[3.10888671875'
    ',3.2080078125,2.94580078125],"mean_acceptance_length":1.3888888888888888,"si'
    'de":"cpu-ngram-k4","speedup":0.7420507623973696,"tpot_median_ns":432329,"tpo'
    't_p90_ns":472774,"ttft_median_ns":1344584},{"acceptance_rate":null,"device":'
    '"mps","draft_tokens":0,"drafter":"none","e2e_median_ns":21331458,"e2e_p90_ns'
    '":38355333,"load_average_first_pass":[3.29248046875,3.24560546875,2.95751953'
    '125],"load_average_last_pass":[3.10888671875,3.2080078125,2.94580078125],"me'
    'an_acceptance_length":null,"side":"mps-plain","speedup":null,"tpot_median_ns'
    '":1205849,"tpot_p90_ns":1824166,"ttft_median_ns":4461791},{"acceptance_rate"'
    ':0.0,"device":"mps","draft_tokens":2,"drafter":"draft-model","e2e_median_ns"'
    ':46656959,"e2e_p90_ns":52428333,"load_average_first_pass":[3.29248046875,3.2'
    '4560546875,2.95751953125],"load_average_last_pass":[3.10888671875,3.20800781'
    '25,2.94580078125],"mean_acceptance_length":1.0,"side":"mps-draft-model-k2","'
    'speedup":0.5475170594555084,"tpot_median_ns":2613443,"tpot_p90_ns":2723203,"'
    'ttft_median_ns":6550084},{"acceptance_rate":0.0,"device":"mps","draft_tokens'
    '":4,"drafter":"draft-model","e2e_median_ns":51965625,"e2e_p90_ns":66571833,"'
    'load_average_first_pass":[3.29248046875,3.24560546875,2.95751953125],"load_a'
    'verage_last_pass":[3.10888671875,3.2080078125,2.94580078125],"mean_acceptanc'
    'e_length":1.0,"side":"mps-draft-model-k4","speedup":0.4049281420689005,"tpot'
    '_median_ns":3364259,"tpot_p90_ns":3694439,"ttft_median_ns":6419250},{"accept'
    'ance_rate":0.2413793103448276,"device":"mps","draft_tokens":2,"drafter":"ngr'
    'am","e2e_median_ns":22201041,"e2e_p90_ns":25122042,"load_average_first_pass"'
    ':[3.29248046875,3.24560546875,2.95751953125],"load_average_last_pass":[3.108'
    '88671875,3.2080078125,2.94580078125],"mean_acceptance_length":1.388888888888'
    '8888,"side":"mps-ngram-k2","speedup":1.1910377971817492,"tpot_median_ns":119'
    '2039,"tpot_p90_ns":1285338,"ttft_median_ns":3893583},{"acceptance_rate":0.17'
    '5,"device":"mps","draft_tokens":4,"drafter":"ngram","e2e_median_ns":22292125'
    ',"e2e_p90_ns":30905208,"load_average_first_pass":[3.29248046875,3.2456054687'
    '5,2.95751953125],"load_average_last_pass":[3.10888671875,3.2080078125,2.9458'
    '0078125],"mean_acceptance_length":1.3888888888888888,"side":"mps-ngram-k4","'
    'speedup":1.0510592097103861,"tpot_median_ns":1147629,"tpot_p90_ns":1687558,"'
    'ttft_median_ns":2966833}],"skipped":{},"timed_passes":30},"timer":"time.perf'
    '_counter_ns","verification":{"cannot_recompute":["the raw times of each pass'
    ": checked for form, then used for every statistic; the CPU that verifies can"
    'not observe them again","the reference outputs: checked for count, length an'
    'd vocabulary, then hashed; the verifier has no model to generate them","the '
    "accepted counts of each draft-model trace: checked against the token identit"
    'y only; the verifier has no draft model to propose the drafts","the model di'
    "gests, the reference lead and the token check of each pass: the lead must be"
    ' above zero, the counts complete and the mismatches zero","the environment, '
    'the load averages and the elapsed times: checked for form and bounds only"],'
    '"recomputed":["the config through its parser, and its digest","the request m'
    'ix and its digest, from the SHA-256 draw rule","both parameter counts, with '
    'a closed form of the verifier\'s own","the sides, the rotation positions of t'
    'he timed passes and every pass count","each plain and n-gram trace and each '
    "lookup source count, from the reference outputs and a direct n-gram search o"
    'f the verifier\'s own","each draft length of a draft-model trace, from its ac'
    'cepted counts","the acceptance figures of each side, from its trace","each T'
    "TFT, TPOT and end-to-end latency, each nearest-rank statistic and each pass "
    'sum, from the raw times","each speedup and its parts and each model row, wit'
    'h exact fractions of the verifier\'s own","the digest and the lengths of the '
    'reference outputs","the summary and the SHA-256 seal"]}}'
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
