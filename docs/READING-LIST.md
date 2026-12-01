# Annotated Bibliography: Model Size × Agent Harness for Small Open-Weight Models

*For an independent study on one RTX 3090 (24 GB) using open-weight models. Every entry comes from the verified list. Entries marked **[overlap: high]** or **[overlap: partial]** cover part of the planned study. Unmarked entries are background.*

**A note on the three papers you already know.** Of these, only *Rethinking Scale* (arXiv:2604.19299) was in the verified set, so it is annotated below. *Beyond Benchmarks* (arXiv:2610.34241) and *Can Small Agent Collaboration Beat a Single Big LLM?* (arXiv:2601.11327) were not re-checked here, so they do not get entries.

---

## 1. Closest prior work and the gap

### High overlap: you must position against these two

**Harness Leverage Across Model Size: A Ladder of Five Local Agent Harnesses from 0.75B to 4.7B** — Hao Wang & Ting Huang, 2026, arXiv:2611.21407 (preprint). https://arxiv.org/abs/2611.21407 **[overlap: high]**
- **What it did:** Ran five local harnesses (Mingbird, pi, OpenCode, goose, mini-swe-agent) on Qwen3.5 0.8B and 2B (Q8_0), Granite 4.2 3B (Q4_K_M) and Qwen3.5 4B (Q4_K_M). The test was 18 artifact-producing tasks with a deterministic file checker, on one 8 GB GPU through Ollama.
- **What it found:** The completion-controlling harness (Mingbird, built by the same authors) had the highest mean at every size, and 13 of 16 paired intervals exclude zero. Turning off only the repeat-call block at 0.75B cost 0.411. The authors say four rungs cannot show whether the harness effect grows or shrinks with size, and they make no claim about a minimum size.
- **Also note:** In one cell, a file-presence scorer gave 1.000 even though 22 of 28 DOIs were invented. Exit status was a poor success signal.
- **Cite for:** the closest prior size × harness grid; the limits it states itself (mixed family and quantization, only four rungs, no minimum-size claim); and scoring cautions.

**It's Not the Capability: Harness Sensitivity Is Non-Monotone Across LLM Agent Tiers** — Yong-eun Cho, 2026, arXiv:2605.26731 (preprint). https://arxiv.org/abs/2605.26731 **[overlap: high]**
- **What it did:** 432 runs crossing six models in four capability tiers with light, balanced and strict harnesses on HEAT-24. The smallest tier was Qwen3.5:2B, LLaMA 3.2 3B and Gemma4:e2B on Ollama with a 4k context.
- **What it found:** Harness sensitivity does not move in one direction with capability. At the 2-3B tier the families diverge wildly: Gemma4:e2B scores 91.7 under every harness, Qwen3.5:2B scores 0 / 58.3 / 4.2, and LLaMA 3.2 3B scores 16.7 / 4.2 / 20.8 (light / balanced / strict).
- **Limits:** One run per cell, one model per tier, different families per tier, and harness complexity varied only through the prompt.
- **Cite for:** a capability-tier × harness-strictness grid that already exists, and direct evidence of the family confound that a single-family ladder removes.

### Partial overlap: the nearest neighbours

| Paper | What it covers | What it does not cover |
|---|---|---|
| *It's Not the Size* (2605.12129) | Three harness conditions on three 2-3B models; a thin wrapper can hurt, and a plan-execute-verify-recover pipeline helps | Only 2-3B, so no size sweep; mixed families |
| *Mingbird* (2610.02001) | Lean, completion-checking harness against goose, opencode and agent-mini across 2B-35B-MoE tiers at Q4_K_M; baseline harnesses nearly collapse at 2B | System evaluation, not a scaling study; a different family per tier |
| *Better Harnesses, Smaller Models* (2607.08938) | Automated harness adaptation (for example, cutting 40+ MCP tools to 7) closes much of the SLM-to-LLM gap | Models are 8-30B (3-8B active); no within-family size axis |
| *EffGen* (2602.00887) | Prompt compression helps a 1.5B model far more than a 32B one (11.2% vs 2.4%) | Compares frameworks; no controlled size-floor grid |
| *Grow the Harness* (2609.26760) | A learned code harness keeps 44.7-45.3% success across sizes; the tool-calling agent falls to 6.7% at 4B | Smallest model is 4B; the harness is grown code, not hand-stripped |
| *How Much Do Structural Tools Help Small Coding Agents?* (2610.33958) | Pre-registered size × tool-set grid on Qwen3 0.6B-32B; small models gain more | Varies tools inside one harness, not full vs stripped |
| *AgentFloor* (2605.00334) | Size-floor ladder from 0.27B to 32B over six tiers of tool-use tasks | Holds the harness fixed |
| *Rethinking Scale* (2604.19299) | Qwen2.5 0.5-7B and others under base, single-agent and multi-agent setups | Financial NLP tasks; the axis is agent paradigm, not harness simplicity |
| *NLT replication* (2607.03953) | Looser natural-language tool format helps smaller models most (+24.0 to +43.1 pp) | Mixed families; tool selection only, not multi-step tasks |
| *Constraint Tax* (2605.26128), *Constrained Decoding … Scale-Dependent Semantic Gap* (2609.23742), *StructureBench* (IJCAI 2026) | Constrained decoding at 0.5-8B: valid syntax, but a semantic cost that depends on size | Single-shot outputs, not agent loops |
| *When Agents Fail to Act* (2601.16280) | Qwen2.5 3B-72B at Q4_K_M; the 3B model fails mostly by never calling the tool | One fixed harness |
| *From Fixed Keys to Readable Schemas* (2609.09476) | 270M-1.7B fine-tuned SLMs under two ways of presenting tools | Single-turn; varies only tool representation |
| *Beyond the Model* (2609.32459), *Empirical Study of Harness Design* (2609.20804), *Pairing Matters* (2610.32131), *Finding the Right Fit* (2610.00917), *Scaffold Effects on GAIA* (2606.08529) | Model × harness interactions that are large and can reverse rankings | Large or frontier models only; no sub-8B ladder |
| *What Does a Harness Buy?* (2610.04433), *System Optimizations for Cost-Efficient Agent Harnesses* (2611.12122) | For capable models the harness mainly changes cost, not accuracy | No small models; this is the counter-hypothesis your study can test |

### What remains unstudied (the novelty claim you can make)

Prior work has already shown that harness choice matters for small local models (2611.21407, 2605.26731, 2610.02001, 2605.12129). So "harness matters at small size" is **not** new by itself.

What no verified paper does is cross a **single-family ladder with five or more rungs from below 1B to about 8B, at the same quantization throughout**, with a **deliberately built full-vs-stripped harness** whose ingredients (tool count, prompt length, constrained output) can be switched on and off separately. None does this on one realistic multi-step tool-use task with repeated runs.

No paper reports an explicit **minimum reliable size** for each harness, defined with a reliability metric such as pass^k, or the **size shift** between harnesses with confidence intervals. The ladder paper says this question is open.

The proposed extension is also untested: whether LoRA distillation inside one harness lowers that floor further, and whether the tuned model transfers to the other harness. Related work warns it may not (DCAS 2608.06113, Harness-Zero 2609.24974).

Claim it narrowly and honestly. Your contribution is the controlled, factorized, single-family measurement of the size floor, not the first evidence that harnesses matter for small models.

---

## 2. Papers by theme

*Each paper appears once, under its main theme.*

### 2.1 Harness design

**Better Harnesses, Smaller Models: Building 90% Cheaper Agents via Automated Harness Adaptation** — Yang, Zhao, Wu & Kästner, 2026, arXiv:2607.08938. https://arxiv.org/abs/2607.08938 **[overlap: partial]**
Maps SLM failure modes to harness adaptations, such as cutting 40+ MCP tools to 7 and adding anti-loop hooks. Adapted harnesses improve 16 of 21 task-SLM pairs, and the best SLM recovers 89.7% of LLM performance at 4% of the cost. *Cite for:* motivation that the harness decides small-model success, and a taxonomy for coding failures.

**Mingbird: A Local-First Agent Harness Enabling Small Open Models to Complete Real Tasks** — Wang & Huang, 2026, arXiv:2610.02001. https://arxiv.org/abs/2610.02001 **[overlap: partial]**
A lean harness with completion checks scores 0.886 against goose 0.631, opencode 0.479 and agent-mini 0.405 on a 288-cell matrix (2B-35B-MoE at Q4_K_M). Baseline harnesses nearly collapse at 2B (opencode 0.017). *Cite for:* evidence that completion control and a lean prompt matter most at 2B, and a reusable baseline protocol.

**It's Not the Size: Harness Design Determines Operational Stability in Small Language Models** — Yong-eun Cho, 2026, arXiv:2605.12129. https://arxiv.org/abs/2605.12129 **[overlap: partial]**
On three 2-3B models, a four-stage plan-execute-verify-recover pipeline reaches VTSR 1.000 on Gemma4 E2B, while a minimal shell wrapper scores below the raw prompt for two of the three models. LLaMA 3.2 3B drops its JSON structure under the raw prompt. *Cite for:* separating structure (verification, recovery) from verbosity in your "simple" arm.

**EffGen: Enabling Small Language Models as Capable Autonomous Agents** — Srivastava, Hussain, Wang, et al., 2026, ICML 2026; arXiv:2602.00887. https://arxiv.org/abs/2602.00887 **[overlap: partial]**
An SLM agent framework with tool-calling prompt compression and routing that beats LangChain, AutoGen and Smolagents on 13 benchmarks. Prompt optimization helps 1.5B far more than 32B (11.2% vs 2.4%). *Cite for:* the strongest prior evidence that harness-side changes help smaller models more.

**Grow the Harness, Not the Context: From Strategy-Free Scaffolds to Reusable Specialist Agents** — Li, Li, Zhao, et al., 2026, arXiv:2609.26760. https://arxiv.org/abs/2609.26760 **[overlap: partial]**
Learns control code from failures. On WebArena-Verified, success stays at 44.7-45.3% from 4B to 120B, while a tool-calling agent falls to 6.7% at 4B, and LLM calls drop 76-92%. *Cite for:* evidence that moving control from the prompt into code prevents small-model collapse.

**What Does a Harness Buy? Tokens, Mostly** — Liu & Han, 2026, arXiv:2610.04433. https://arxiv.org/abs/2610.04433 **[overlap: partial]**
Across seven models and three coding harnesses, gaps between harnesses are 2-5 points (about rerun variance), but some effects depend on the model and costs differ up to 3-4x. *Cite for:* the need for repeated runs, and the counterpoint that harnesses mostly change cost for capable models.

**System Optimizations for Cost-Efficient Agent Harnesses** — Park, Yu, Zhou, et al., 2026, arXiv:2611.12122. https://arxiv.org/abs/2611.12122
Argues that accuracy depends mostly on the LLM while harness factors change cost up to 2.6x. Its Agency platform cuts cost up to 35% with no accuracy loss. *Cite for:* the frontier-scale claim your study can test at 0.5-8B.

**An Empirical Study of Harness Design for Coding Agents** — Fan, Zhang, Ma, et al., 2026, arXiv:2609.20804. https://arxiv.org/abs/2609.20804 **[overlap: partial]**
Across 176 matched settings, planning and predefined tools help weaker models more, while models strong at bash do well with bash only. *Cite for:* component-level ablation design, and the finding that the best harness depends on the model.

**Beyond the Model: Demystifying Harness Effects in Software Engineering Agents** — Hu, Zhang, Yu, et al., 2026, arXiv:2609.32459. https://arxiv.org/abs/2609.32459 **[overlap: partial]**
With ten open-weight Qwen and DeepSeek models, harness benefit depends on model capability. Structured tools and task-specific subagents help most consistently, and context compression can hurt. *Cite for:* a capability × harness-complexity interaction with open models.

**The Scaffold Effect in Coding Agents: Harness Choice as a Hidden Variable in Coding-Agent Evaluation** — Vats & Golev, 2026, arXiv:2607.22585. https://arxiv.org/abs/2607.22585 **[overlap: partial]**
Harness choice changes tokens per solved task by up to 40x, while pass rates within a model differ by only 0-8 points. *Cite for:* treating the model-harness pair as the unit of analysis and reporting token cost.

**When Agents Fail: Model or Harness—Who's to Blame?** — Zhang, Zhang, Shi, et al., 2026, arXiv:2610.32483. https://arxiv.org/abs/2610.32483 **[overlap: partial]**
Proposes Valid Completion Rate, Model-Harness Fit and Interaction Residuals over 52,168 trajectories. Harness rankings shift with model and benchmark. *Cite for:* ready-made model-harness interaction metrics.

**Pairing Matters: Performance, Failures, and Efficiency in Lightweight Coding Agents** — Zhao, Poskitt & Lo, 2026, arXiv:2610.32131. https://arxiv.org/abs/2610.32131 **[overlap: partial]**
A full factorial of 6 harnesses × 3 open models on SWE-bench Verified: resolve rates for one model vary up to 44 points across harnesses, and rankings flip. *Cite for:* a factorial design template with a failure taxonomy.

**Finding the Right Fit: Model-Harness Interactions across Agent Tasks** — Li, Zhou, Teng, et al., 2026, arXiv:2610.00917. https://arxiv.org/abs/2610.00917 **[overlap: partial]**
Across 66 configurations, rankings reverse between harnesses. Fit depends on whether the harness returns failures in a usable form and how it treats malformed tool calls. *Cite for:* mechanisms (usable error feedback, malformed-call tolerance) to control in your harnesses.

**The Scaffolding Matters More Than the Interface: A Controlled Comparison of MCP and CLI Tool Use…** — Alier Forment, Casañ Guerrero, García-Peñalvo & Pereira, 2026, arXiv:2608.08654. https://arxiv.org/abs/2608.08654 **[overlap: partial]**
On one verified git task, minimal CLI-only harnesses completed every run at 5-28x lower cost, and a local 27B model's cost varied 139x. *Cite for:* a one-task, outcome-verified grid design, and logging the tools agents actually use.

**Blind Spots: Where Small Language Models Fall Behind Frontier Models on Terminal Tasks** — Suvarna, Desai & Elgohary, 2026, arXiv:2610.39006. https://arxiv.org/abs/2610.39006 **[overlap: partial]**
SLMs are worse at choosing the successful trajectory and are overconfident. Qwen3.5-9B scores 43.1 with lean harnesses but 25.0 with OpenHands. *Cite for:* a heavy harness hurting a 9B model.

**Three Roles, One Model: Role Orchestration at Inference Time to Close the Performance Gap Between Small and Large Agents** — McClendon, Gallego-Feliciano, Zervoudakis & Saravanos, 2026, arXiv:2604.11465. https://arxiv.org/abs/2604.11465 **[overlap: partial]**
On one 24 GB GPU, a three-role scaffold lifts Qwen3-8B AppWorld goal completion from 5.4% to 8.9% (FP16) and from 3.0% to 5.9% (AWQ). *Cite for:* same hardware class and family, and FP16 vs 4-bit as a control.

**Natural Language Tools: A Natural Language Approach to Tool Calling In Large Language Agents** — Johnson, Pain & West, 2025, arXiv:2510.14453. https://arxiv.org/abs/2510.14453 **[overlap: partial]**
Replacing JSON tool calls with natural-language outputs raised accuracy by 18.4 pp and cut output variance by 70%, with open-weight models gaining most. *Cite for:* counter-evidence that strict JSON may penalize weaker models.

**The Remarkable Effectiveness of Providing AI Agents with Natural Language Tools: A Replication Study Validating NLT Performance Across 14 Models** — Somma, Plante & Premji, 2026, arXiv:2607.03953. https://arxiv.org/abs/2607.03953 **[overlap: partial]**
NLT adds 14.9 pp overall. Smaller and non-native-tool models gain +24.0 to +43.1 pp, while some frontier models see smaller or reversed gains. *Cite for:* the prior that format simplicity interacts with capability.

**The Bitter Lesson of Tool Calling** — Patel, Sen, Lumer & Subbiah, 2026, arXiv:2608.06370. https://arxiv.org/abs/2608.06370 **[overlap: partial]**
Programmatic (code) tool calling matches or beats JSON in 11 of 14 models on BFCL v4, and the benefit tracks model capability. *Cite for:* justifying the action format chosen for each arm.

**Executable Code Actions Elicit Better LLM Agents (CodeAct)** — Wang, Chen, Yuan, et al., 2024, ICML 2024; arXiv:2402.01030. https://arxiv.org/abs/2402.01030 **[overlap: partial]**
Python code actions raise success by up to 20% across 17 LLMs compared with JSON or text actions. *Cite for:* action format as a harness dimension.

**Brief Is Better: Non-Monotonic Chain-of-Thought Budget Effects in Function-Calling Language Agents** — Xuan Qi, 2026, arXiv:2604.02155. https://arxiv.org/abs/2604.02155 **[overlap: partial]**
With Qwen2.5-1.5B on BFCL, a 32-token CoT raises accuracy from 44% to 64%, while a 256-token CoT drops it to 25%. A function-routing template brings hallucinated functions to 0%. *Cite for:* short structured reasoning vs free-form ReAct at 1.5B.

**Less is More: Optimizing Function Calling for LLM Execution on Edge Devices** — Paramanayakam, Karatzas, Anagnostopoulos & Stamoulis, 2024, DATE 2025; arXiv:2411.15399. https://arxiv.org/abs/2411.15399 **[overlap: partial]**
Showing a reduced tool set raised agentic success and cut execution time up to 70% and power up to 40% on edge hardware. *Cite for:* the tool-count factor.

**RAG-MCP: Mitigating Prompt Bloat in LLM Tool Selection via Retrieval-Augmented Generation** — Gan & Sun, 2025, arXiv:2505.03275. https://arxiv.org/abs/2505.03275 **[overlap: partial]**
Retrieving only relevant MCP schemas more than tripled selection accuracy (43.13% vs 13.62%), and accuracy fell sharply as distractor tools grew. *Cite for:* quantifying prompt bloat.

**How Many Tools Should an LLM Agent See? A Chance-Corrected Answer** — Repantis, Gawde, Singh & Blackwell, 2026, arXiv:2605.24660. https://arxiv.org/abs/2605.24660
A learned policy showing about 7 of 370 tools nearly matches 50-tool coverage (90.3% vs 90.8%), and adaptive shortlists improve selection with a frontier model. *Cite for:* a principled way to report the number of exposed tools.

**Route, Don't Overload: Large Tool Spaces Are a Cost Problem, and the Payoff of Subagents Depends on the Model** — Matin, Taheri Dezaki, Saboksayr & Janvekar, 2026, NeurIPS 2026 workshop poster. https://neurips.cc/virtual/2026/169814 **[overlap: partial]**
For a capable model, large tool spaces are mostly a cost problem, while a weaker model does better with a single dynamic agent. *Cite for:* the best tool-allocation design depending on model strength.

**ToolChoiceConfusion: Causal Minimal Tool Filtering for Reliable LLM Agents** — Suresh Babu & Ganesh Iyer, 2026, arXiv:2606.06284. https://arxiv.org/abs/2606.06284 **[overlap: partial]**
Showing one tool per step matches the strongest causal baseline and cuts tokens by about 90%. *Cite for:* a concrete design for the stripped condition, and its metrics.

**Lost in Implicit Routing: How LLM Agents Fail to Load Relevant Skills at Scale** — Liu, Chen & Zhang, 2026, arXiv:2610.18522. https://arxiv.org/abs/2610.18522 **[overlap: partial]**
With 1,000 irrelevant skills, recall of loaded skills falls from 73.6% to 27.4%; masking irrelevant descriptions largely fixes it. *Cite for:* menu size as a harness variable.

**Retrieval Models Aren't Tool-Savvy: Benchmarking Tool Retrieval for Large Language Models** — Shi, Wang, Yan, et al., 2025, Findings of ACL 2025; arXiv:2503.01763. https://aclanthology.org/2025.findings-acl.1258
The best retriever reaches only 33.83 nDCG@10, and retrieved tools cut GPT-3.5's ToolBench pass rate from 62.0 to 50.6. *Cite for:* the caveat that retrieval-trimmed tool lists cost success, which favours a hand-scoped tool set.

**ToolDreamer: Instilling LLM Reasoning Into Tool Retrievers** — Sengupta, Zhou, Araki, et al., 2025, EACL 2026; arXiv:2510.19791. https://arxiv.org/abs/2510.19791
Conditioning retrievers on LLM-generated hypothetical tool descriptions improves retrieval on ToolRet. *Cite for:* related work on cutting tools in context.

**Dynamic Tool Dependency Retrieval for Lightweight Function Calling** — Patel, Belli, Jalalirad, et al., 2025, arXiv:2512.17052. https://arxiv.org/abs/2512.17052
Plan-aware tool retrieval improves on-device function-calling success by 23-104% over static retrievers. *Cite for:* a possible middle-ground harness.

**EASYTOOL: Enhancing LLM-based Agents with Concise Tool Instruction** — Yuan, Song, Chen, et al., 2024/2025, NAACL 2025; arXiv:2401.06201. https://aclanthology.org/2025.naacl-long.44 **[overlap: partial]**
Concise, standardized tool instructions cut tokens and improve tool use. *Cite for:* the short-prompt, concise-spec side of the stripped harness.

**Tool Documentation Enables Zero-Shot Tool-Usage with Large Language Models** — Hsieh, Chen, Li, et al., 2023, arXiv:2308.00675. https://arxiv.org/abs/2308.00675
Documentation-only zero-shot prompts match few-shot demonstrations and beat them with hundreds of tools. *Cite for:* dropping demonstrations from a minimal prompt.

**From Docs to Descriptions: Smell-Aware Evaluation of MCP Server Descriptions** — Wang, Li, Sun, et al., 2026, arXiv:2602.18914. https://arxiv.org/abs/2602.18914
Description "smells" are common across 10,831 MCP servers and shift LLM tool selection. *Cite for:* controlling tool-description quality in both arms.

**Don't Adapt Small Language Models for Tools; Adapt Tool Schemas to the Models** — Lee, Song, Han, Pyun & Jo, 2025, ACL 2026; arXiv:2510.07248. https://arxiv.org/abs/2510.07248 **[overlap: partial]**
Renaming tool components to match pretraining familiarity improves SLM accuracy up to 17% and cuts schema-misalignment errors by 80%. *Cite for:* hallucinated tool names as a failure, and schema design for small models.

**An Empirical Study on the Effects of System Prompts in Instruction-Tuned Models for Code Generation** — Cheng & Mastropaolo, 2026, arXiv:2602.15228. https://arxiv.org/abs/2602.15228 **[overlap: partial]**
More detailed system prompts do not reliably improve correctness, and few-shot can hurt larger code models. *Cite for:* system-prompt detail effects depending on configuration.

**SHarP: Saliency-based Pruning of Agent Harnesses** — Gao, Wu, Qian, et al., 2026, arXiv:2610.04178. https://arxiv.org/abs/2610.04178 **[overlap: partial]**
Ablation-based saliency shows most harnesses are highly redundant and keep their performance after heavy pruning. *Cite for:* a principled way to derive the stripped harness from the full one.

**Compiling Deterministic Structure into SLM Harnesses** — Chong, Ohsaki & Ng, 2026, arXiv:2604.17450. https://arxiv.org/abs/2604.17450
Teacher critiques compile small-model workflows into DAGs and deterministic code, reaching 91.3-99.3% on GSM-Hard. *Cite for:* moving work out of the SLM into deterministic structure (math only).

**Making Prospective Memory SLM-Shaped: Typed Intention Stores for Small-Model Agents** — Zhao & Wu, 2026, arXiv:2609.01272. https://arxiv.org/abs/2609.01272
Keeping logic in code with typed actions raises Gemma-E2B on PM-Bench from 4.2% to 66.2% Set-F1 with no training. *Cite for:* the "SLM-shaped harness" principle.

**Understanding the Benefits of Scaffolds through Computational Separations** — Gai, Block & Risteski, 2026, arXiv:2610.27157. https://arxiv.org/abs/2610.27157
With small models, a stateful harness beats a student distilled from its traces because of a representational limit; a larger student narrows the gap. *Cite for:* theory on why harnesses shift the size floor, and a caution for distillation.

**Adapting the Interface, Not the Model: Runtime Harness Adaptation for Deterministic LLM Agents** — Xu, Wen & Li, 2026, arXiv:2605.22166. https://arxiv.org/abs/2605.22166 **[overlap: partial]**
Life-Harness turns recurring failures into fixed interventions. With Qwen3-4B it beats Meta-Harness by 28.7 points across 18 open backbones. *Cite for:* adapting the harness instead of the weights.

**Meta-Harness: End-to-End Optimization of Model Harnesses** — Lee, Nair, Zhang, et al., 2026, arXiv:2603.28052. https://arxiv.org/abs/2603.28052
An agentic search over harness code improves text classification by 7.7 points with 4x fewer context tokens. *Cite for:* automated harness search.

**Self-Harness: Harnesses That Improve Themselves** — Zhang, Zhang, Li, et al., 2026, arXiv:2606.09498. https://arxiv.org/abs/2606.09498
Agents that edit their own harness improved all 9 model-benchmark pairs, with relative gains up to 132%. *Cite for:* the best harness being model-specific.

**One Recipe, Many Harnesses: What Self-Evolution Encodes Across Languages and Models** — Yang, Yang, Wang, Pujar & Hirzel, 2026, arXiv:2608.10178. https://arxiv.org/abs/2608.10178 **[overlap: partial]**
Evolved harnesses beat a minimal seed harness and mini-SWE-agent in most language × model cells by compensating for model-specific defects. *Cite for:* the harness as a compensation layer.

**Beyond Weight Updates: Evolving Agent Harnesses for Domain Specialization** — BoHao Chen, 2026, arXiv:2611.25380. https://arxiv.org/abs/2611.25380 **[overlap: partial]**
Harness evolution recovers most of the gains from RL/SFT weight updates at a fraction of the compute, and combining both works best. *Cite for:* harness and weights as complementary levers.

**Scaffold Effects on GAIA: A Controlled Comparison** — Jason Starace, 2026, arXiv:2606.08529. https://arxiv.org/abs/2606.08529 **[overlap: partial]**
A pre-registered study of 3 scaffolds × 5 API models: scaffold choice moved accuracy up to 28 points, and more capable models were not less scaffold-sensitive. *Cite for:* a pre-registered scaffold × model design template.

**Business Truth, not SQL Accuracy: A Rule-Gated 7B Analytics Agent Outperforms a Direct-Prompted 32B Baseline** — Morris Lee, 2026, arXiv:2608.09254. https://arxiv.org/abs/2608.09254 **[overlap: partial]**
A rule-gated 7B agent beats a direct-prompted 32B (+0.237 Business Truth Rate), though the intervals widen to include zero. *Cite for:* structure substituting for size, and honest interval reporting.

**Bud ContextCompact 2.0: Context Compaction for Agent Success and Accuracy with Small Language Models and Constrained Context Windows** — VG & PS, 2026, arXiv:2610.25516. https://arxiv.org/abs/2610.25516 **[overlap: partial]**
Compaction raises a 1.2B model's recall accuracy to 0.335, against 0.176 with full history. *Cite for:* context management helping small models most.

**The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management** — Lindenbauer, Slinko, Felder, et al., 2025, DL4C @ NeurIPS 2025; arXiv:2508.21433. https://arxiv.org/abs/2508.21433 **[overlap: partial]**
Masking old observations halves cost and matches LLM summarization across five model configurations. *Cite for:* a simpler component equalling a complex one, and a lean-harness feature.

**ACON: Optimizing Context Compression for Long-horizon LLM Agents** — Kang, Chen, Han, et al., 2025, ICML 2026; arXiv:2510.00615. https://arxiv.org/abs/2510.00615 **[overlap: partial]**
Optimized context compression cuts peak tokens 26-54% and helps smaller LMs as agents by up to 46%. *Cite for:* leaner context helping small models.

**Agentless: Demystifying LLM-based Software Engineering Agents** — Xia, Deng, Dunn & Zhang, 2024, FSE 2025; arXiv:2407.01489. https://arxiv.org/abs/2407.01489 **[overlap: partial]**
A fixed three-phase process with no agent loop reached 32.00% on SWE-bench Lite at $0.70 per issue. *Cite for:* a simpler scaffold matching complex agents.

**SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering** — Yang, Jimenez, Wettig, et al., 2024, NeurIPS 2024; arXiv:2405.15793. https://arxiv.org/abs/2405.15793 **[overlap: partial]**
Interface design choices change agent performance with the model held fixed. *Cite for:* the interface as an experimental variable.

**AgentOccam: A Simple Yet Strong Baseline for LLM-Based Web Agents** — Yang, Liu, Chaudhary, et al., 2024, ICLR 2025; arXiv:2410.13825. https://arxiv.org/abs/2410.13825
Aligning only the observation and action spaces beat the WebArena state of the art by 9.8 points. *Cite for:* a precedent for a simpler interface.

**Live-SWE-agent: Can Software Engineering Agents Self-Evolve on the Fly?** — Xia, Wang, Yang, Wei & Zhang, 2025, arXiv:2511.13646. https://arxiv.org/abs/2511.13646
Starting from bash-only mini-SWE-agent and evolving its own tools, it reaches 77.4% on SWE-bench Verified with frontier models. *Cite for:* a minimal harness baseline.

**ReAct: Synergizing Reasoning and Acting in Language Models** — Yao, Zhao, Yu, et al., 2022, ICLR 2023; arXiv:2210.03629. https://arxiv.org/abs/2210.03629
Interleaving reasoning and actions gave +34 points on ALFWorld and +10 on WebShop. *Cite for:* defining the free-form "full harness" loop.

**ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models** — Xu, Peng, Lei, et al., 2023, arXiv:2305.18323. https://arxiv.org/abs/2305.18323 **[overlap: partial]**
Planning first gives about 5x token efficiency, and planning is offloaded from 175B to a fine-tuned 7B. *Cite for:* a planner-first stripped design.

**An LLM Compiler for Parallel Function Calling** — Kim, Moon, Tabrizi, et al., 2023, ICML 2024; arXiv:2312.04511. https://arxiv.org/abs/2312.04511
A DAG planner with a parallel executor gives up to 3.7x lower latency and about 9% higher accuracy than ReAct. *Cite for:* structured planner-executor harnesses (the basis of TinyAgent).

**Reflexion: Language Agents with Verbal Reinforcement Learning** — Shinn, Cassano, Berman, et al., 2023, NeurIPS 2023; arXiv:2303.11366. https://arxiv.org/abs/2303.11366
Verbal self-reflection in memory reaches 91% pass@1 on HumanEval. *Cite for:* reflection and memory as full-harness components.

**MRKL Systems: A modular, neuro-symbolic architecture…** — Karpas, Abend, Belinkov, et al., 2022, arXiv:2205.00445. https://arxiv.org/abs/2205.00445
Proposes routing queries to neural and symbolic modules. *Cite for:* history of tool-augmented architectures.

**MemGPT: Towards LLMs as Operating Systems** — Packer, Wooders, Lin, et al., 2023, arXiv:2310.08560. https://arxiv.org/abs/2310.08560
OS-style memory tiers extend context inside a limited window. *Cite for:* a heavy harness component that a stripped harness drops.

**OpenHands: An Open Platform for AI Software Developers as Generalist Agents** — Wang, Li, Song, et al., 2024, ICLR 2025; arXiv:2407.16741. https://arxiv.org/abs/2407.16741
An open, sandboxed agent platform evaluated on 15 tasks. *Cite for:* an example of a heavy general-purpose harness.

**DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines** — Khattab, Singhvi, Maheshwari, et al., 2023, ICLR 2024; arXiv:2310.03714. https://arxiv.org/abs/2310.03714 **[overlap: partial]**
Compiled pipelines make 770M-13B open models competitive with expert prompt chains for GPT-3.5. *Cite for:* harness optimization narrowing the gap between small and large models.

**GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning** — Agrawal, Tan, Soylu, et al., 2025, ICLR 2026; arXiv:2507.19457. https://arxiv.org/abs/2507.19457
Reflective prompt evolution beats GRPO by 6% on average with up to 35x fewer rollouts. *Cite for:* tuning the prompt vs tuning the weights (LoRA) as alternatives.

**Automated Design of Agentic Systems** — Hu, Lu & Clune, 2024, ICLR 2025; arXiv:2408.08435. https://arxiv.org/abs/2408.08435
Meta Agent Search finds agent designs that beat hand-designed ones and transfer across models. *Cite for:* scaffold design alone giving large gains.

**Darwin Godel Machine: Open-Ended Evolution of Self-Improving Agents** — Zhang, Hu, Lu, Lange & Clune, 2025, arXiv:2505.22954. https://arxiv.org/abs/2505.22954
Self-rewriting of the scaffold raised SWE-bench from 20.0% to 50.0%. *Cite for:* harness changes more than doubling success with fixed weights.

**Architectural Design Decisions in AI Agent Harnesses** — Hu Wei, 2026, arXiv:2604.18071. https://arxiv.org/abs/2604.18071
An analysis of 70 agent projects finds five design dimensions and five archetypes. *Cite for:* vocabulary to describe how your two arms differ.

**Harness Engineering: Anatomy, Architecture, and Evolution of Coding Agents — A Source-Code Study of Eleven Systems** — Barbaste, Darrigol, Vu & Wiltberger, 2026, arXiv:2609.00006. https://arxiv.org/abs/2609.00006
A source analysis of 11 production harnesses with 29 design patterns and a 90-line minimum-viable-harness scaffold. *Cite for:* defining the "full" harness, and the minimal scaffold.

**Before the First Edit? Measuring When Coding-Agent Guidance Actually Arrives** — Thupakula Sai Varun, 2026, arXiv:2610.35992. https://arxiv.org/abs/2610.35992
A local one-JSON-action-per-turn harness with Qwen2.5-Coder: only 15 of 76 runs changed source, and planning did not improve correctness. *Cite for:* the local strict-harness method, and the many samples needed because base rates are low.

**Towards a Science of Scaling Agent Systems** — Kim, Gu, Park, et al., 2025, arXiv:2512.08296. https://arxiv.org/abs/2512.08296 **[overlap: partial]**
Returns from multi-agent coordination shrink or turn negative once single-agent baselines are strong, ranging from +80.8% to -70.0%. *Cite for:* the best architecture depending on capability.

**Improving Environment-Agnostic Agents: The Role of Scaffolding** — Sergey Rodionov, 2026, arXiv:2610.22289. https://arxiv.org/abs/2610.22289
A single prompt change and a scripted controller changed outcomes, though the gains came with higher token cost. *Cite for:* small scaffold edits mattering, and the cost confound.

**Delegent: A Multi-Agent Harness That Reduces Cost without Sacrificing Performance** — Gu & Lin, 2026, arXiv:2611.33098. https://arxiv.org/abs/2611.33098
Delegating bounded subtasks to local SLMs (down to 2B) cut frontier cost up to 67%, mostly through one prompt instruction. *Cite for:* which subtasks small models can handle.

**Learning from Failures: Heterogeneous Graph Memory for Small Language Model Tool-Using Agents** — Li, Song, Dong & Kong, 2026, arXiv:2609.28003. https://arxiv.org/abs/2609.28003
Failure-aware experience memory improves small-model success on tau-Bench and AppWorld, targeting premature writes and repeated failed calls. *Cite for:* an SLM structural-error taxonomy.

**LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models** — Jiang, Wu, Lin, Yang & Qiu, 2023, EMNLP 2023; arXiv:2310.05736. https://arxiv.org/abs/2310.05736
Up to 20x prompt compression with little performance loss. *Cite for:* the prompt-length axis.

### 2.2 Model size and scaling

**Rethinking Scale: Deployment Trade-offs of Small Language Models under Agent Paradigms** — Xinlin Wang (ACL version); Wang & Brorsson (arXiv), 2026, ACL 2026 Industry; arXiv:2604.19299. https://aclanthology.org/2026.acl-industry.123/ **[overlap: partial]**
Open models under 10B, including Qwen2.5 0.5-7B, on 20 financial datasets: single agents with tools give the best performance-cost balance. *Cite for:* the closest size × paradigm grid in the same family. *(Already known to you.)*

**AgentFloor: How Far Up the tool use Ladder Can Small Open-Weight Models Go?** — Karmakar & Chatterjee, 2026, arXiv:2605.00334. https://arxiv.org/abs/2605.00334 **[overlap: partial]**
16 open models from 0.27B to 32B on a six-tier ladder: small models handle short structured tool use, scale alone does not explain the boundary, and the harness and corpus are released. *Cite for:* the most direct tool-use size floor, and reusable materials.

**How Much Do Structural Tools Help Small Coding Agents? A Pre-Registered Scale Study of Code Localization** — Saurav Bellam, 2026, arXiv:2610.33958. https://arxiv.org/abs/2610.33958 **[overlap: partial]**
170,500 episodes on Qwen3 0.6B-32B: tools add more for small models, but small models convert shown answers into action less often. A placebo arm controls for tool output. *Cite for:* a pre-registration and placebo-control template in one family.

**When Is Smaller Greener? Right-Sizing Language Models for Agentic AI** — Siraj & Barbati, 2026, arXiv:2610.19345. https://arxiv.org/abs/2610.19345 **[overlap: partial]**
Derives the task lengths at which models swap efficiency rankings from per-step reliability; 72 of 88 observed crossovers fell in the predicted range. *Cite for:* framing the floor as task length × per-step reliability, and energy per completed task.

**The Illusion of Diminishing Returns: Measuring Long Horizon Execution in LLMs** — Sinha, Arun, Goel, Staab & Geiping, 2025, ICLR 2026; arXiv:2509.09677. https://arxiv.org/abs/2509.09677
Small per-step gains compound over long tasks, and models degrade by conditioning on their own earlier errors. *Cite for:* the floor depending on task length, and logging per-step accuracy.

**APTBench: Benchmarking Agentic Potential of Base LLMs During Pre-Training** — Qin, Xi, Huang, et al., 2025, arXiv:2510.24397. https://arxiv.org/abs/2510.24397
Qwen3 base models show a clear gap at 1.7B (SWE 24.3 vs 38.8 at 4B). *Cite for:* an expected step between 1.7B and 4B in Qwen3.

**Scaling Agents via Continual Pre-training** — Su, Zhang, Li, et al., 2025, arXiv:2509.13310. https://arxiv.org/abs/2509.13310
Deep-research accuracy averages 20.4% at 1B, 32.7% at 4B and 48.9% at 30B. *Cite for:* a prior on where small models land.

**Scaling Laws for Tool-Use Agents via Controllable Environment Synthesis** — Szot, Abnar, Attia, et al., 2026, arXiv:2610.37648. https://arxiv.org/abs/2610.37648 **[overlap: partial]**
849 SFT models on Qwen3.5 2B-27B: tool and database diversity matters more than task count. *Cite for:* composing the distillation data and the size-data trade-off.

**Agent RL Scaling Law: Agent RL with Spontaneous Code Execution for Mathematical Problem Solving** — Mai, Xu, Li, et al., 2025, arXiv:2505.07773. https://arxiv.org/abs/2505.07773
Learned tool use scales 1.5B < 7B < 32B, and gains taper beyond 4 tool calls. *Cite for:* the tool-call budget as a harness setting.

**Emergent Abilities of Large Language Models** — Wei, Tay, Bommasani, et al., 2022, TMLR; arXiv:2206.07682. https://arxiv.org/abs/2206.07682
Abilities absent in small models appear above some scale, including prompting strategies themselves. *Cite for:* framing the size floor.

**Are Emergent Abilities of Large Language Models a Mirage?** — Schaeffer, Miranda & Koyejo, 2023, NeurIPS 2023; arXiv:2304.15004. https://arxiv.org/abs/2304.15004
Apparent emergence often comes from nonlinear metrics. *Cite for:* reporting continuous measures alongside binary success.

**Predicting Emergent Abilities with Infinite Resolution Evaluation** — Hu, Liu, Han, et al., 2023, ICLR 2024; arXiv:2310.03262. https://arxiv.org/abs/2310.03262
PassUntil measures very small success rates through massive sampling. *Cite for:* estimating the near-zero rates of 0.5B models.

**Understanding Emergent Abilities of Language Models from the Loss Perspective** — Du, Zeng, Dong & Tang, 2024, NeurIPS 2024; arXiv:2403.15796. https://arxiv.org/abs/2403.15796
Some abilities stay at chance until pre-training loss drops below a threshold, even with continuous metrics. *Cite for:* the floor being a real threshold.

**Predicting Emergent Capabilities by Finetuning** — Snell, Wallace, Klein & Levine, 2024, arXiv:2411.16035 (early version at COLM 2024). https://arxiv.org/abs/2411.16035
Fine-tuning moves emergence toward less capable models, and emergence laws can be fitted. *Cite for:* measuring how far LoRA lowers the floor.

**Observational Scaling Laws and the Predictability of Language Model Performance** — Ruan, Maddison & Hashimoto, 2024, NeurIPS 2024; arXiv:2405.10938. https://arxiv.org/abs/2405.10938
Agent performance is predictable from simple benchmarks, with programming ability the main driver. *Cite for:* fitting sigmoid success curves.

**Prescriptive Scaling Reveals the Evolution of Language Model Capabilities** — Zhang, Jin, Syrgkanis & Kakade, 2026, ICML 2026 (oral); arXiv:2602.15327. https://arxiv.org/abs/2602.15327
Capability boundaries are fitted with monotone sigmoid quantile regression over about 7k checkpoints. *Cite for:* the curve-fitting method.

**Forecasting Frontier Language Model Agent Capabilities** — Pimpale, Højmark, Scheurer & Hobbhahn, 2025, arXiv:2502.15850. https://arxiv.org/abs/2502.15850
Compares forecasting methods and separates low-elicitation agents from state-of-the-art agents. *Cite for:* sigmoid score-vs-capability fits for agents.

**Densing Law of LLMs** — Xiao, Cai, Zhao, et al., 2024, arXiv:2412.04315. https://arxiv.org/abs/2412.04315
Maximum capacity density doubles about every three months. *Cite for:* fixing one family and release, and expressing effects as "effective parameters".

**Incompressible Knowledge Probes: Estimating Black-Box LLM Parameter Counts via Factual Capacity** — Bojie Li, 2026, arXiv:2604.24827. https://arxiv.org/abs/2604.24827
Factual knowledge shows no density gain over time, while procedural skills do. *Cite for:* agent skill as compressible procedural ability.

**Scaling Laws for Neural Language Models** — Kaplan, McCandlish, Henighan, et al., 2020, arXiv:2001.08361. https://arxiv.org/abs/2001.08361
Loss follows power laws in size, data and compute. *Cite for:* size as a predictable driver.

**Training Compute-Optimal Large Language Models** — Hoffmann, Borgeaud, Mensch, et al., 2022, NeurIPS 2022; arXiv:2203.15556. https://arxiv.org/abs/2203.15556
Parameters and tokens should scale equally for compute-optimal training. *Cite for:* scaling-law background.

**Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws** — Sardana, Portes, Doubov & Frankle, 2023, ICML 2024; arXiv:2401.00448. https://arxiv.org/abs/2401.00448
Heavy inference demand favours smaller, longer-trained models. *Cite for:* the deployment case for finding the smallest reliable model.

**Inverse Scaling: When Bigger Isn't Better** — McKenzie, Lyzhov, Pieler, et al., 2023, TMLR; arXiv:2306.09479. https://arxiv.org/abs/2306.09479
Reports inverse and U-shaped scaling, driven for example by distractor tasks. *Cite for:* the possibility of size effects that do not move in one direction.

**Chain-of-Thought Prompting Elicits Reasoning in Large Language Models** — Wei, Wang, Schuurmans, et al., 2022, NeurIPS 2022; arXiv:2201.11903. https://arxiv.org/abs/2201.11903
The benefit of CoT appears only in sufficiently large models. *Cite for:* prompting gains depending on scale.

**Brevity Constraints Reverse Performance Hierarchies in Language Models** — MD Azizul Hakim, 2026, arXiv:2604.00025. https://arxiv.org/abs/2604.00025 **[overlap: partial]**
Across 31 models (0.5B-405B), brevity constraints change and sometimes reverse which size does best. *Cite for:* size × output-constraint interaction (not agentic).

**Procedural-skill SFT across capacity tiers: A W-Shaped pre-SFT Trajectory…** — Igor Strozzi, 2026, arXiv:2605.11907. https://arxiv.org/abs/2605.11907 **[overlap: partial]**
Qwen3.5 0.8B/2B/4B SFT lift is roughly uniform across sizes, and a strict answer extractor undercounted free-form answers. *Cite for:* non-monotonic size effects, and the scoring artifact.

**Scaling Small Agents Through Strategy Auctions** — Alazraki, Shen, Bachrach & Mathur, 2026, ICML 2026; arXiv:2602.02751. https://arxiv.org/abs/2602.02751 **[overlap: partial]**
Small agents keep pace on simple tasks but fall behind as complexity rises. *Cite for:* the floor depending on task complexity.

**Not Every Call Needs a Frontier Model: Per-Call-Site Evaluation of Small Language Models…** — Kasnesis, Chatzigeorgiou, Toumanidis & Contiero Syropoulou, 2026, NeurIPS 2026 workshop; arXiv:2610.09021. https://arxiv.org/abs/2610.09021 **[overlap: partial]**
A 4B model was worse than its 2B sibling at grounded actuation, and capability order differs by call site. *Cite for:* "bigger is not always better" within a family, and per-step thresholds.

**Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters** — Snell, Lee, Xu & Kumar, 2024, ICLR 2025; arXiv:2408.03314. https://arxiv.org/abs/2408.03314
With FLOPs matched, a smaller model plus test-time compute can beat a 14x larger model. *Cite for:* the compute-vs-parameters trade.

**Can 1B LLM Surpass 405B LLM? Rethinking Compute-Optimal Test-Time Scaling** — Liu, Gao, Zhao, et al., 2025, arXiv:2502.06703. https://arxiv.org/abs/2502.06703
With PRM-guided search, a 1B model beats a 405B one on MATH-500. *Cite for:* inference scaffolding lowering the effective floor (math only).

### 2.3 Small models and tool calling

**When Agents Fail to Act: A Diagnostic Framework for Tool Invocation Reliability in Multi-Agent LLM Systems** — Huang, Malwe & Wang, 2026, ICAIBD 2026; arXiv:2601.16280. https://arxiv.org/abs/2601.16280 **[overlap: partial]**
Qwen2.5 at Q4_K_M under Ollama: 3B reaches about 13-15% success against 49-59% at 7B, and about 89% of 3B failures are omissions (the tool is never called). *Cite for:* where the floor sits for 4-bit Qwen, and tool omission as the dominant failure.

**From Fixed Keys to Readable Schemas: Small Language Models for Vehicle Agent Function Calls** — Jafarzadeh Asl, Yu & Partovi Nia, 2026, NeurIPS 2026 workshop; arXiv:2609.09476. https://arxiv.org/abs/2609.09476 **[overlap: partial]**
On seen functions a 270M model can match 1.7B, but schema-in-prompt scales better on held-out functions. The authors conclude representation matters more than size. *Cite for:* size × tool-presentation at the target scale.

**Do I Need the Cloud? Uncertainty-Aware Step-Level Handoff for Small Language Model Agents** — Abolfazl Younesi, 2026, NeurIPS 2026 workshop; arXiv:2610.07816. https://arxiv.org/abs/2610.07816
Multi-turn success is 48.0% for Qwen2.5-1.5B alone against 82.0% for 7B alone. *Cite for:* Qwen baselines suggesting a floor between 1.5B and 7B.

**TinyLLM: Evaluation and Optimization of Small Language Models for Agentic Tasks on Edge Devices** — Haque, Rahman, Gupta, et al., 2025, arXiv:2511.22138. https://arxiv.org/abs/2511.22138 **[overlap: partial]**
On BFCL, 1-3B models clearly beat sub-1B models; the best hybrid fine-tune reaches 65.74% overall. *Cite for:* size-tier evidence and fine-tuning baselines.

**Small Models, Big Tasks: An Exploratory Empirical Study on Small Language Models for Function Calling** — Kavathekar, Donakanti, Kumaraguru & Vaidhyanathan, 2025, EASE 2025; arXiv:2504.19277. https://arxiv.org/abs/2504.19277 **[overlap: partial]**
SLMs often fail the output format, improve with few-shot examples, and do best fine-tuned. *Cite for:* format adherence as the main bottleneck.

**CallNavi, A Challenge and Empirical Study on LLM Function Calling and Routing** — Song, Tang, Lothritz, et al., 2025, EASE 2025; arXiv:2501.05255. https://arxiv.org/abs/2501.05255 **[overlap: partial]**
Models under 10B were unstable on nested calls, and JSON beat YAML. *Cite for:* choosing JSON for the strict arm, and sub-4B collapse.

**Advancing SLM Tool-Use Capability using Reinforcement Learning** — Paprunia, Kharidia & Doshi, 2025, arXiv:2509.04518. https://arxiv.org/abs/2509.04518 **[overlap: partial]**
Before training, Qwen2.5-1.5B's accuracy was 3.4%; GRPO with a strict-JSON reward lifts it to 26.6% with 100% JSON validity (small custom evaluation). *Cite for:* strict-JSON failure at 1.5-3B.

**Keyword Harnesses Fail Open: A Cheap Diagnostic Ladder for Tool-Use Claims in Small Language Models** — Juan S. Santillana, 2026, arXiv:2610.02142. https://arxiv.org/abs/2610.02142 **[overlap: partial]**
Lenient keyword scoring hid that a 1B model emitted no valid calls (0/6); a 3.3 GPU-hour SFT repaired it. *Cite for:* strict validation and negative prompts in scoring.

**Small Reasoning Models are Instruction Followers in Function Calling** — Taheri, Heydari, Naaman & Fatemi, 2026, arXiv:2608.22472. https://arxiv.org/abs/2608.22472 **[overlap: partial]**
Calls generated in instruction-following format beat native tool-calling mode and hold up under quantization. *Cite for:* native vs prompt-based call format.

**Scaling Agentic Capabilities, Not Context: Efficient Reinforcement Finetuning for Large Toolspaces** — Gupta, Vajreshwari, Pandya, et al., 2026, arXiv:2603.06713. https://arxiv.org/abs/2603.06713 **[overlap: partial]**
Eager tool loading saturates SLM context; learned iterative loading lets a 4B model approach frontier agents. *Cite for:* context load as the limit, and a training-based alternative.

**TinyAgent: Function Calling at the Edge** — Erdogan, Lee, Jha, et al., 2024, EMNLP 2024 Demo; arXiv:2409.00608. https://arxiv.org/abs/2409.00608 **[overlap: partial]**
Fine-tuned 1.1B/7B models with tool retrieval and quantization match GPT-4-Turbo on their own Mac-assistant task. *Cite for:* shrinking prompt and tools plus fine-tuning in one harness.

**Octopus v2: On-device language model for super agent** — Chen & Li, 2024, arXiv:2404.01744. https://arxiv.org/abs/2404.01744
Functional tokens let a 2B model skip tool descriptions entirely (95% shorter context). *Cite for:* the most constrained end of the harness spectrum.

**Octo-planner: On-device Language Model for Planner-Action Agents** — Chen, Li, Guo & Shen, 2024, arXiv:2406.18082. https://arxiv.org/abs/2406.18082
A fine-tuned 3.8B planner reaches 97% in-domain success. *Cite for:* distilling plans into about 4B.

**Octopus v4: Graph of language models** — Chen & Li, 2024, arXiv:2404.19296. https://arxiv.org/abs/2404.19296
A small router dispatches queries to specialist models (MMLU 74.8). *Cite for:* minor related work on routing.

**MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases** — Liu, Zhao, Iandola, et al., 2024, ICML 2024; arXiv:2402.14905. https://arxiv.org/abs/2402.14905
Sub-1B models come close to LLaMA-v2 7B on narrow API-calling tasks. *Cite for:* the floor depending on task scope.

**Hammer: Robust Function-Calling for On-Device Language Models via Function Masking** — Lin, Wen, Peng, et al., 2024, ICLR 2025; arXiv:2410.04587. https://arxiv.org/abs/2410.04587
Masking function names counters overfitting to naming conventions; Qwen-based small checkpoints are released. *Cite for:* sensitivity to tool names, and baselines.

**xLAM: A Family of Large Action Models to Empower AI Agent Systems** — Zhang, Lan, Zhu, et al., 2024, NAACL 2025; arXiv:2409.03215. https://aclanthology.org/2025.naacl-long.578
Agent models from 1B to 8x22B, ranked first on BFCL at release. *Cite for:* small function-calling baselines.

**Small LLMs Are Weak Tool Learners: A Multi-LLM Agent** — Shen, Li, Chen, et al., 2024, EMNLP 2024; arXiv:2401.07324. https://aclanthology.org/2024.emnlp-main.929/
Splitting the work into planner, caller and summarizer small LLMs beats a single agent. *Cite for:* small models struggling with the whole loop.

**On the Tool Manipulation Capability of Open-source Large Language Models** — Xu, Hong, Li, et al., 2023, arXiv:2305.16504. https://arxiv.org/abs/2305.16504 **[overlap: partial]**
System prompts, retrieved demonstrations and output-style rules raise open-model success up to 90%. *Cite for:* scaffolding closing the open-model gap.

**Gorilla: Large Language Model Connected with Massive APIs** — Patil, Zhang, Wang & Gonzalez, 2024, NeurIPS 2024; arXiv:2305.15334. https://arxiv.org/abs/2305.15334
A retriever-aware fine-tuned model hallucinates less; introduces APIBench with AST matching. *Cite for:* AST-based checking of calls.

**Toolformer: Language Models Can Teach Themselves to Use Tools** — Schick, Dwivedi-Yu, Dessì, et al., 2023, NeurIPS 2023; arXiv:2302.04761. https://arxiv.org/abs/2302.04761
Self-taught tool use lifts zero-shot performance. *Cite for:* tool use lifting small models above their size class.

**NexusRaven: A Commercially-Permissive Language Model for Function Calling** — Srinivasan, Dong, Zhu, et al., 2023, NeurIPS 2023 workshop. https://neurips.cc/virtual/2023/82919
With demonstration retrieval, a 13B open model significantly outperforms GPT-4. *Cite for:* scaffolding standing in for scale.

**Extending FunctionGemma for Practical On-Device Mobile Function Calling** — Rezagholizadeh & Samiee, 2026, EMNLP 2026; arXiv:2609.25373. https://arxiv.org/abs/2609.25373
SFT lifts a 270M model from 29.3% to 76.5% end-to-end. *Cite for:* sub-0.5B models usable in one narrow harness.

**Achieving Tool Calling Functionality in LLMs Using Only Prompt Engineering Without Fine-Tuning** — Shengtao He, 2024, arXiv:2407.04997. https://arxiv.org/abs/2407.04997
Reports 100% success with prompt-defined tool calling (small evaluation). *Cite with caution for:* prompt format vs native calling.

**Tool Calling is Linearly Readable and Steerable in Language Models** — Wu, Wang, Cho, et al., 2026, arXiv:2605.07990. https://arxiv.org/abs/2605.07990
Steering vectors switch tool choice in 4-27B models, but Gemma 3 270M could not be steered and 1B reached 31% at 15 tools. *Cite for:* weak tool-selection encoding below about 1B (steering, not task accuracy).

**Improving Small-Scale Large Language Models Function Calling for Reasoning Tasks** — Manduzio, Galatolo, Cimino, et al., 2024, arXiv:2410.18890. https://arxiv.org/abs/2410.18890
DPO on correct vs incorrect teacher chains improves small-model function calling. *Cite for:* using failed trajectories as negatives.

### 2.4 Distillation and fine-tuning

**Distilling LLM Agent into Small Models with Retrieval and Code Tools** — Kang, Jeong, Lee, Cho & Hwang, 2025, NeurIPS 2025 (Spotlight); arXiv:2505.17612. https://arxiv.org/abs/2505.17612 **[overlap: partial]**
0.5B/1.5B/3B students trained on agent trajectories match the next size up trained with CoT distillation. *Cite for:* the baseline method for the extension, and "one size step" effect framing.

**Harness-Aware Distillation for Small Language Model Agents** — Choi, Moon, Nam & Lee, 2026, arXiv:2610.02858. https://arxiv.org/abs/2610.02858 **[overlap: partial]**
Distils only what the teacher adds beyond a fixed harness, giving fewer loops and better recovery with no reward labels. *Cite for:* the main prior work for the extension.

**Harness-Zero: Harness Distillation via Agent-as-Harness** — Ye, Lu, Dong, Su & Song, 2026, arXiv:2609.24974. https://arxiv.org/abs/2609.24974 **[overlap: partial]**
Fine-tuning moves a rich harness into the weights: success without the harness rises from 23.3% to 44.3%, above the 41.7% reached with it. *Cite for:* distilling the harness into the model, then deploying lean.

**DCAS: Decoupling CLI Agent Scaffolding to Internalize Planning across Scaffolds** — Thangarajah, Chen & Hassan, 2026, arXiv:2608.06113. https://arxiv.org/abs/2608.06113 **[overlap: partial]**
Models fine-tuned on OpenHands trajectories degrade under other scaffolds; untuned base models do not. *Cite for:* the lock-in risk, so test the tuned model in both harnesses.

**SFT or RL for Tool-Calling Agents? A Controlled Study Across Data, Method, and Scale** — Laskar, Fu & TN, 2026, REALM @ EMNLP 2026; arXiv:2609.17848. https://arxiv.org/abs/2609.17848 **[overlap: partial]**
On Qwen3 0.6B-32B, LoRA SFT is strongest in-distribution (15 of 18 settings) and beats full fine-tuning. *Cite for:* LoRA SFT as the default for the extension.

**Data Turnstile: A Scalable Open Framework for Function-Calling Data Generation** — Ramakrishnan & Sharma, 2026, arXiv:2607.29250. https://arxiv.org/abs/2607.29250 **[overlap: partial]**
After fine-tuning, Qwen3-0.6B reaches 75.9% on BFCL single-turn, and Qwen3-1.7B goes from 6.6% to 31.1% on tau2 Telecom. *Cite for:* fine-tuning lowering the floor in Qwen3, and a data source.

**Progress-Aware Distillation for Mitigating Stagnation in Small Language Model Agents** — Cao, Sathe, Wang, et al., 2026, NeurIPS 2026; arXiv:2610.19439. https://arxiv.org/abs/2610.19439 **[overlap: partial]**
SFT-distilled SLMs (0.6-8B) stagnate by repeating failed strategies; penalizing stagnation improves success. *Cite for:* looping as a failure mode, and a remedy.

**On-Policy Distillation with Curriculum Turn-level Guidance for Multi-turn Agents** — Li, Zheng, Song, et al., 2026, arXiv:2606.15912. https://arxiv.org/abs/2606.15912
Mixing teacher and student turns beats plain on-policy distillation for Qwen3 students, and smaller students gain more. *Cite for:* a within-family distillation recipe.

**SOD: Step-wise On-policy Distillation for Small Language Model Agents** — Zhong, Zheng, Song, et al., 2026, arXiv:2605.07725. https://arxiv.org/abs/2605.07725
Per-step distillation strength counters cascading tool-call errors; a 0.6B student reaches 26.13% on AIME 2025. *Cite for:* on-policy distillation for sub-1B students.

**On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes** — Agarwal, Vieillard, Zhou, et al., 2023, ICLR 2024; arXiv:2306.13649. https://arxiv.org/abs/2306.13649
GKD trains students on their own outputs with teacher feedback. *Cite for:* the foundation of on-policy distillation.

**MiniLLM: On-Policy Distillation of Large Language Models** — Gu, Dong, Wei & Huang, 2023, ICLR 2024; arXiv:2306.08543. https://arxiv.org/abs/2306.08543
Reverse-KL on-policy distillation works across 120M-13B. *Cite for:* alternatives to plain SFT.

**Small Models Struggle to Learn from Strong Reasoners** — Li, Yue, Xu, et al., 2025, Findings of ACL 2025; arXiv:2502.12143. https://aclanthology.org/2025.findings-acl.1301
Models of 3B or fewer learn better from short chains or smaller teachers. *Cite for:* preferring short trajectories for tiny students.

**Internalizing Tool Knowledge in Small Language Models via QLoRA Fine-Tuning** — Shemla, Yakobe, Agarwal, Patel & El Maghraoui, 2026, arXiv:2605.17774. https://arxiv.org/abs/2605.17774 **[overlap: partial]**
QLoRA-tuned 4B models with no tool descriptions in the prompt beat untuned models given full descriptions, with 82.6% shorter input. *Cite for:* fine-tuning replacing prompt overhead.

**Small agents should know what their tools do** — Kovalenko & Redchych, 2026, arXiv:2610.35981. https://arxiv.org/abs/2610.35981 **[overlap: partial]**
LoRA on Qwen3-4B raises success from 53% to 99% in-distribution; refusal data in public corpora causes tool avoidance. *Cite for:* 4B LoRA gains and data cautions.

**A Systematic Evaluation of Trajectory Data Curation for LoRA Fine-Tuning of Code Agents** — Yunze Han, 2026, ICIC 2026; arXiv:2607.17205. https://arxiv.org/abs/2607.17205 **[overlap: partial]**
Quality-based selection beats random by up to 3.6% at 2,000 trajectories, and 7B resolve rates are near zero. *Cite for:* how many teacher trajectories to keep, and choosing tasks small models can pass.

**Search, Do not Guess: Teaching Small Language Models to Be Effective Search Agents** — Liu, Sun, Chen, Zhang & Zhao, 2026, arXiv:2604.04651. https://arxiv.org/abs/2604.04651 **[overlap: partial]**
A fixed always-search policy beats standard agent distillation by 17.3 points, and adaptive strategies hurt SLMs. *Cite for:* simpler fixed policies suiting small models.

**Reinforcement Learning with Verifiable Rewards for Small Search Agents** — Jayadas, Plaat, Serra-Gómez & P, 2026, arXiv:2609.28765. https://arxiv.org/abs/2609.28765 **[overlap: partial]**
GRPO on Qwen3.5-0.8B gives a 3.8x gain in exact match, while the Search-R1 sparse reward does worst. *Cite for:* large-model recipes not scaling down unchanged.

**Replacing thinking with tool usage enables reasoning in small language models** — Rainone, Bakker & Memisevic, 2025, arXiv:2507.05065. https://arxiv.org/abs/2507.05065 **[overlap: partial]**
A constrained DSL tool trace lets models up to 3B use extra inference compute. *Cite for:* constrained interaction formats helping small models.

**APIGen-MT: Agentic Pipeline for Multi-Turn Data Generation via Simulated Agent-Human Interplay** — Prabhakar, Liu, Zhu, et al., 2025, NeurIPS 2025 D&B; arXiv:2504.03601. https://arxiv.org/abs/2504.03601 **[overlap: partial]**
Verified multi-turn trajectories train xLAM-2 (1B-70B), which beats GPT-4o on tau-bench. *Cite for:* a recipe for verified multi-turn distillation.

**Agent Memory Distillation: Empowering Small LLM Agents with Hierarchical Teacher Memory** — Kim, Kim & Hwang, 2026, arXiv:2608.07169. https://arxiv.org/abs/2608.07169 **[overlap: partial]**
Training-free teacher memories add +27.2 points on AppWorld, and 4B students gain most. *Cite for:* a context-level alternative to LoRA.

**Knowledge in the Harness, Reliability in the Weights: Teacher-Free Co-Evolution of an LLM Agent** — Zhang, Ren, Zhou & Meng, 2026, arXiv:2611.15268. https://arxiv.org/abs/2611.15268 **[overlap: partial]**
Rules in skills rescue unsolved tasks, while LoRA weights make solved tasks reliable, for a 12B model on τ²-bench. *Cite for:* splitting gains between harness and weights.

**Agent Lumos: Unified and Modular Training for Open-Source Language Agents** — Yin, Brahman, Ravichander, et al., 2024, ACL 2024; arXiv:2311.05657. https://arxiv.org/abs/2311.05657
Plan, ground and execute modules let small open models beat larger agents. *Cite for:* decomposing the loop into narrow steps.

**FireAct: Toward Language Agent Fine-tuning** — Chen, Shu, Shareghi, et al., 2023, arXiv:2310.05915. https://arxiv.org/abs/2310.05915
500 GPT-4 trajectories improve Llama2-7B on HotpotQA by 77%. *Cite for:* fine-tuning on teacher trajectories in one ReAct harness.

**AgentTuning: Enabling Generalized Agent Abilities for LLMs** — Zeng, Liu, Lu, et al., 2024, Findings of ACL 2024; arXiv:2310.12823. https://aclanthology.org/2024.findings-acl.181
Mixing agent trajectories with general instructions keeps general ability. *Cite for:* the risk of over-specializing.

**Agent-FLAN: Designing Data and Methods of Effective Agent Tuning for Large Language Models** — Chen, Liu, Wang, et al., 2024, Findings of ACL 2024; arXiv:2403.12881. https://arxiv.org/abs/2403.12881
Format-following is entangled with agent reasoning, and negative samples reduce hallucinated calls. *Cite for:* the mechanism a strict-format harness acts on.

**AgentRefine: Enhancing Agent Generalization through Refinement Tuning** — Fu, He, Wang, et al., 2025, ICLR 2025; arXiv:2501.01702. https://arxiv.org/abs/2501.01702
Agent-tuned models overfit held-in environments and make formatting errors elsewhere. *Cite for:* testing the tuned model on a held-out harness.

**SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training** — Chu, Zhai, Yang, et al., 2025, ICML 2025; arXiv:2501.17161. https://arxiv.org/abs/2501.17161
SFT memorizes, RL generalizes, and SFT is still needed to stabilize format. *Cite for:* harness-convention memorization risk.

**LoRA: Low-Rank Adaptation of Large Language Models** — Hu, Shen, Wallis, et al., 2021, ICLR 2022; arXiv:2106.09685. https://arxiv.org/abs/2106.09685
Low-rank adapters match full fine-tuning with far fewer trainable parameters. *Cite for:* the foundation of the extension.

**QLoRA: Efficient Finetuning of Quantized LLMs** — Dettmers, Pagnoni, Holtzman & Zettlemoyer, 2023, NeurIPS 2023; arXiv:2305.14314. https://arxiv.org/abs/2305.14314
4-bit frozen base plus LoRA keeps 16-bit quality. *Cite for:* fine-tuning on a single 24 GB GPU.

**LoRA Learns Less and Forgets Less** — Biderman, Portes, Gonzalez Ortiz, et al., 2024, TMLR; arXiv:2405.09673. https://arxiv.org/abs/2405.09673
LoRA underperforms full fine-tuning on the target domain but preserves base ability. *Cite for:* the trade-off when testing across harnesses.

**APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets** — Liu, Hoang, Zhang, et al., 2024, NeurIPS 2024 D&B; arXiv:2406.18518. https://arxiv.org/abs/2406.18518
A 1B model trained on verified data surpasses GPT-3.5-Turbo on BFCL. *Cite for:* a three-stage filter for teacher trajectories.

**ToolACE: Winning the Points of LLM Function Calling** — Liu, Huang, Zeng, et al., 2024, ICLR 2025; arXiv:2409.00920. https://arxiv.org/abs/2409.00920
Synthetic data brings an 8B model to state of the art on BFCL. *Cite for:* data synthesis, and an 8B anchor.

**Nemotron-Research-Tool-N1: Exploring Tool-Using Language Models with Reinforced Reasoning** — Zhang, Dong, Zhang, et al., 2025, ICLR 2026; arXiv:2505.00024. https://arxiv.org/abs/2505.00024
A format-plus-correctness binary reward trains 7B/14B models past GPT-4o, and SFT-then-RL does not necessarily beat pure RL. *Cite for:* RL rewards that fit a strict format.

**Nanbeige4.2-3B: Unlocking Agentic Capabilities in a Compact Model** — Yang, Huang, Lan, et al., 2026, arXiv:2607.22083. https://arxiv.org/abs/2607.22083
A 3B looped model trained from scratch is reported to beat 9-12B general models on agentic benchmarks. *Cite for:* training pushing the 3B cell.

**AgenticQwen: Training Small Agentic Language Models with Dual Data Flywheels…** — Lyu, Wang, Zheng, et al., 2026, ACL 2026 Industry. https://aclanthology.org/2026.acl-industry.37/
Error-driven RL data flywheels let small models approach larger ones. *Cite for:* alternatives to trajectory distillation.

**Mock Worlds, Real Skills: Building Small Agentic Language Models with Synthetic Tasks, Simulated Environments, and Rubric-Based Rewards** — Lyu, Wang, Shen, Huang & Xu, 2026, arXiv:2601.22511. https://arxiv.org/abs/2601.22511
Synthetic tasks with mock tools and rubric rewards train small models past larger baselines. *Cite for:* training environments without real APIs.

**ToolExpander: Extending the Frontiers of Tool-Using Reinforcement Learning to Weak LLMs** — Chen, Wang, Li, et al., 2025, arXiv:2510.07737. https://arxiv.org/abs/2510.07737
GRPO collapses at 1.5B when no rollout succeeds; substituting few-shot examples fixes it. *Cite for:* choosing SFT first at small sizes.

**ToolRL: Reward is All Tool Learning Needs** — Qian, Acikgoz, He, et al., 2025, arXiv:2504.13958. https://arxiv.org/abs/2504.13958
Reward-design study: 17% over base and 15% over SFT. *Cite for:* RL after SFT.

**Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning** — Jin, Zeng, Yue, et al., 2025, arXiv:2503.09516. https://arxiv.org/abs/2503.09516
RL search agents gain 41% at 7B and 20% at 3B over RAG. *Cite for:* the canonical agentic RLVR recipe.

**ReTool: Reinforcement Learning for Strategic Tool Use in LLMs** — Feng, Huang, Qu, et al., 2025, arXiv:2504.11536. https://arxiv.org/abs/2504.11536
SFT-then-RL with a code interpreter reaches 67% on AIME at 32B. *Cite for:* the SFT-then-RL pattern.

**ToRL: Scaling Tool-Integrated RL** — Li, Zou & Liu, 2025, arXiv:2503.23383. https://arxiv.org/abs/2503.23383
Tool RL from base models works down to 1.5B on math. *Cite for:* feasibility of small-model tool RL.

**Tool-Star: Empowering LLM-Brained Multi-Tool Reasoner via Reinforcement Learning** — Dong, Chen, Li, et al., 2025, arXiv:2505.16410. https://arxiv.org/abs/2505.16410
Multi-tool SFT-then-RL with a 3B backbone. *Cite for:* building multi-tool trajectories.

**Agentic Reinforced Policy Optimization** — Dong, Mao, Ma, et al., 2025, arXiv:2507.19849. https://arxiv.org/abs/2507.19849
Token entropy rises right after tool calls, and branching there helps. *Cite for:* where small models are most uncertain.

**RAGEN: Understanding Self-Evolution in LLM Agents via Multi-Turn Reinforcement Learning** — Wang, Wang, Wang, et al., 2025, arXiv:2504.20073. https://arxiv.org/abs/2504.20073
Multi-turn RL with Qwen2.5-0.5B hits an "Echo Trap" collapse. *Cite for:* failure modes in training tiny agents.

**VerlTool: Towards Holistic Agentic Reinforcement Learning with Tool Use** — Jiang, Lu, Li, et al., 2025, arXiv:2509.01055. https://arxiv.org/abs/2509.01055
A modular RL framework for tool use. *Cite for:* tooling.

**SkyRL-Agent: Efficient RL Training for Multi-turn LLM Agent** — Cao, Li, Zhao, et al., 2025, arXiv:2511.16108. https://arxiv.org/abs/2511.16108
Efficient multi-turn RL; a better AST-search tool improves training. *Cite for:* tooling.

**Agent Lightning: Train ANY AI Agents with Reinforcement Learning** — Luo, Zhang, He, et al., 2025, arXiv:2508.03680. https://arxiv.org/abs/2508.03680
RL training of unmodified agents. *Cite for:* tooling.

**Agent Lightning v1.0: Towards Harnessed Agentic RL** — He, Zhang, Zhou, et al., 2026, arXiv:2608.17528. https://arxiv.org/abs/2608.17528
RL through the deployed harness lifts Qwen3.5-9B from 41.8% to 56.4% on SWE-bench Verified. *Cite for:* training inside the evaluation harness.

**SWE-RL: Advancing LLM Reasoning via Reinforcement Learning on Open Software Evolution** — Wei, Duchenne, Copet, et al., 2025, NeurIPS 2025; arXiv:2502.18449. https://arxiv.org/abs/2502.18449
A rule-based patch reward brings a 70B model to 41.0% on SWE-bench Verified. *Cite for:* a large-scale contrast.

**Training Software Engineering Agents and Verifiers with SWE-Gym** — Pan, Wang, Neubig, et al., 2024, ICML 2025; arXiv:2412.21139. https://arxiv.org/abs/2412.21139
Trajectory fine-tuning gives up to 19% absolute gains. *Cite for:* scaffold-specific trajectory fine-tuning.

**SWE-smith: Scaling Data for Software Engineering Agents** — Yang, Lieret, Jimenez, et al., 2025, NeurIPS 2025 D&B; arXiv:2504.21798. https://arxiv.org/abs/2504.21798
50k synthesized task instances train a 32B model to 40.2%. *Cite for:* generating training tasks.

**SWE-Dev: Building Software Engineering Agents with Training and Inference Scaling** — Wang, Hou, Wei, Tang & Dong, 2025, Findings of ACL 2025; arXiv:2506.07636. https://arxiv.org/abs/2506.07636
7B/32B models reach 23.4% and 36.6%. *Cite for:* trajectory-scaled SFT trends.

**R2E-Gym: Procedural Environments and Hybrid Verifiers for Scaling Open-Weights SWE Agents** — Jain, Singh, Shetty, et al., 2025, arXiv:2504.07164. https://arxiv.org/abs/2504.07164
8.7K executable environments, with hybrid verifiers reaching 51%. *Cite for:* sources of environments.

**Skywork-SWE: Unveiling Data Scaling Laws for Software Engineering in LLMs** — Zeng, Li, Xiao, et al., 2025, arXiv:2506.19290. https://arxiv.org/abs/2506.19290
SFT performance keeps rising with data and does not saturate. *Cite for:* sizing the trajectory set.

**AgentBank: Towards Generalized LLM Agents via Fine-Tuning on 50000+ Interaction Trajectories** — Song, Xiong, Zhao, et al., 2024, Findings of EMNLP 2024; arXiv:2410.07706. https://arxiv.org/abs/2410.07706
Scaling trajectory data improves general agent ability. *Cite for:* a data-scale reference.

**Agent Data Protocol: Unifying Datasets for Diverse, Effective Fine-tuning of LLM Agents** — Song, Ramaneti, Sheikh, et al., 2025, ICLR 2026 (oral); arXiv:2510.24702. https://arxiv.org/abs/2510.24702
Converting 13 datasets into one format gives about 20% SFT gains. *Cite for:* rendering trajectories into your harness's format.

**AgentOhana: Design Unified Data and Training Pipeline for Effective Agent Learning** — Zhang, Lan, Murthy, et al., 2024, arXiv:2402.15506. https://arxiv.org/abs/2402.15506
A unified trajectory pipeline that trains xLAM-v0.1. *Cite for:* earlier format unification.

**AgentGym: Evolving Large Language Model-based Agents across Diverse Environments** — Xi, Ding, Chen, et al., 2024, ACL 2025 (as "Evaluating and Training…"); arXiv:2406.04151. https://arxiv.org/abs/2406.04151
14 environments plus AgentEvol self-evolution. *Cite for:* environment infrastructure.

**Trial and Error: Exploration-Based Trajectory Optimization for LLM Agents** — Song, Yin, Yue, et al., 2024, ACL 2024; arXiv:2403.02502. https://arxiv.org/abs/2403.02502
DPO on failed vs expert trajectories (ETO) beats baselines. *Cite for:* a cheap step after SFT.

**Watch Every Step! LLM Agent Learning via Iterative Step-Level Process Refinement** — Xiong, Song, Zhao, et al., 2024, EMNLP 2024; arXiv:2406.11176. https://arxiv.org/abs/2406.11176
Step-level Monte Carlo rewards give contrastive training pairs. *Cite for:* process supervision.

**ReAct Meets ActRe: When Language Agents Enjoy Training Data Autonomy** — Yang, Li, Yan, et al., 2024, arXiv:2403.14589. https://arxiv.org/abs/2403.14589
QLoRA on Mistral-7B with self-annotated trajectories reaches 96% on AlfWorld. *Cite for:* low-compute self-training.

**AgentInstruct: Toward Generative Teaching with Agentic Flows** — Mitra, Del Corro, Zheng, et al., 2024, arXiv:2407.03502. https://arxiv.org/abs/2407.03502
25M synthetic pairs train Orca-3. *Cite for:* synthetic teacher data.

**Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes** — Hsieh, Li, Yeh, et al., 2023, Findings of ACL 2023; arXiv:2305.02301. https://arxiv.org/abs/2305.02301
A 770M T5 trained with rationales outperforms 540B PaLM on one benchmark. *Cite for:* distillation background.

**Reducing Cognitive Overhead in Tool Use via Multi-Small-Agent Reinforcement Learning** — Wang, Liu, Yang, et al., 2025, arXiv:2508.08882. https://arxiv.org/abs/2508.08882
Specialized tool agents improve stability over a single agent. *Cite for:* less load per call helping.

**SkillCore: Internalizing Generalizable Skills via Scaffolding-Removed Fine-Tuning** — Liu, Ai, Dong, et al., 2026, arXiv:2611.32246. https://arxiv.org/abs/2611.32246
Removing skill-loading steps from trajectories improves Qwen3-8B by 54.4%. *Cite for:* moving scaffolding into the weights.

**LIMI: Less is More for Agency** — Xiao, Jiang, Sun, et al., 2025, arXiv:2509.17567. https://arxiv.org/abs/2509.17567
78 curated demonstrations beat 10K samples on large models. *Cite for:* small curated sets (untested on tiny models).

**Tmax: A simple recipe for terminal agents** — Ivison, Yin, Shao, et al., 2026, arXiv:2606.23321. https://arxiv.org/abs/2606.23321
An open RL recipe that the authors report works from 2B to 27B; a 9B model reaches 33% on Terminal-Bench 2.0. *Cite for:* an open small-agent training recipe.

**Learning When to Ask: Advisor-Aware Post-Training for SLM Agents** — Singh & Vaddina, 2026, OE-Agent @ ACML 2026; arXiv:2611.27443. https://arxiv.org/abs/2611.27443
Adding an advisor through the harness alone failed for SLMs, while post-training lifted TextWorld from 24.5% to 77.3%. *Cite for:* the counterpoint that harness changes alone may not be enough.

**Sibyl: An Efficient Small-large Model Collaboration Framework for Long-horizon Tasks** — Fang, Zhang, Shao, et al., 2026, arXiv:2610.05383. https://arxiv.org/abs/2610.05383
An RL-trained 0.6B agent that consults the cloud at chosen steps beats baselines on ALFWorld and WebShop. *Cite for:* how small RL-trained agents can go.

### 2.5 Benchmarks and evaluation

**The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models** — Patil, Mao, Yan, et al., 2025, ICML 2025 (PMLR 267). https://proceedings.mlr.press/v267/patil25a.html
AST-based function-calling evaluation; multi-turn memory and long-horizon reasoning remain open. *Cite for:* metric design, and a base tool-calling check per size.

**CAREFUL-Bench: Effect-Aware, Judge-Free Evaluation of Multi-Turn LLM Function Calling** — Kovalenko & Redchych, 2026, arXiv:2611.02978. https://arxiv.org/abs/2611.02978 **[overlap: partial]**
A judge-free replay scorer on BFCL multi-turn across 11 open models (0.6-8B, including Qwen3 0.6/1.7/4/8B); doc hints made no difference. *Cite for:* waste and safety scoring, and data points in your size range.

**τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains** — Yao, Shinn, Razavi & Narasimhan, 2024, ICLR 2025; arXiv:2406.12045. https://arxiv.org/abs/2406.12045
Introduces pass^k; gpt-4o's pass^8 in retail is below 25%. *Cite for:* defining "reliably completes".

**τ²-Bench: Evaluating Conversational Agents in a Dual-Control Environment** — Barres, Dong, Ray, Si & Narasimhan, 2025, ICML 2026 (oral); arXiv:2506.07982. https://arxiv.org/abs/2506.07982
Adds dual control and a no-user mode, and separates reasoning errors from communication errors. *Cite for:* a candidate task and an easier control mode.

**ToolSandbox: A Stateful, Conversational, Interactive Evaluation Benchmark for LLM Tool Use Capabilities** — Lu, Holleis, Zhang, et al., 2024, Findings of NAACL 2025; arXiv:2408.04682. https://arxiv.org/abs/2408.04682
Stateful tools with milestone scoring. *Cite for:* partial credit near the floor.

**AppWorld: A Controllable World of Apps and People for Benchmarking Interactive Coding Agents** — Trivedi, Khot, Hartmann, et al., 2024, ACL 2024; arXiv:2407.18901. https://arxiv.org/abs/2407.18901
457 APIs with state-based tests; GPT-4o solves about 49%. *Cite for:* a deterministic local task (likely too hard for small models without a subset).

**AgentBoard: An Analytical Evaluation Board of Multi-turn LLM Agents** — Ma, Zhang, Zhu, et al., 2024, NeurIPS 2024 D&B (oral); arXiv:2401.13178. https://arxiv.org/abs/2401.13178
A progress-rate metric beyond binary success. *Cite for:* a graded secondary metric.

**NESTFUL: A Benchmark for Evaluating LLMs on Nested Sequences of API Calls** — Basu, Abdelaziz, Kate, et al., 2024/2025, EMNLP 2025; arXiv:2409.03797. https://arxiv.org/abs/2409.03797
GPT-4o reaches only 28% full-sequence accuracy on nested calls. *Cite for:* setting the difficulty of chained calls.

**Towards Reliable Benchmarking: A Contamination Free, Controllable Evaluation Framework for Multi-step LLM Function Calling** — Maekawa, Hassell, Pezeshkpour, Mitchell & Hruschka, 2025, ICLR 2026; arXiv:2509.26553. https://arxiv.org/abs/2509.26553 **[overlap: partial]**
Controllable depth and distractors; restating variable values each step raised GPT-5 from 62.5% to 81.3%. *Cite for:* varying distractor tools, and a cheap harness trick.

**MCP-Bench: Benchmarking Tool-Using LLM Agents with Complex Real-World Tasks via MCP Servers** — Wang, Chang, Patel, et al., 2025, ICLR 2026; arXiv:2508.20453. https://arxiv.org/abs/2508.20453
28 live servers and 250 tools; 20 LLMs struggle. *Cite for:* a realistic many-tool environment.

**OSWorld-MCP: Benchmarking MCP Tool Invocation In Computer-Use Agents** — Jia, Liao, Zhang, et al., 2025, arXiv:2510.24563. https://arxiv.org/abs/2510.24563
Exposing all 158 tools instead of a filtered subset cut Gemini-2.5-Pro accuracy from 20.5 to 15.5. *Cite for:* the cost of tool bloat.

**TRAJECT-Bench: A Trajectory-Aware Benchmark for Evaluating Agentic Tool Use** — He, Dai, He, et al., 2025, arXiv:2510.04550. https://arxiv.org/abs/2510.04550
Scores tool selection, arguments and ordering; finds similar-tool confusion. *Cite for:* trajectory-level metrics.

**ComplexFuncBench: Exploring Multi-Step and Constrained Function Calling under Long-Context Scenario** — Zhong, Du, Zhang, Hu & Tang, 2025, arXiv:2501.10132. https://arxiv.org/abs/2501.10132
Function calling in long, constrained contexts degrades even strong models. *Cite for:* indirect support that long prompts hurt.

**ACEBench: Who Wins the Match Point in Tool Usage?** — Chen, Hao, Liu, et al., 2025, Findings of EMNLP 2025 (as "A Comprehensive Evaluation of LLM Tool Usage"); arXiv:2501.12851. https://arxiv.org/abs/2501.12851
Normal, Special (underspecified) and Agent categories. *Cite for:* underspecified requests and error causes.

**When2Call: When (not) to Call Tools** — Ross, Mahabaleshwarkar & Suhara, 2025, NAACL 2025; arXiv:2504.18851. https://arxiv.org/abs/2504.18851
Tests when to call, ask or abstain; preference training beats SFT. *Cite for:* scoring spurious and missing calls.

**MetaTool Benchmark for Large Language Models: Deciding Whether to Use Tools and Which to Use** — Huang, Shi, Li, et al., 2023, ICLR 2024; arXiv:2310.03128. https://arxiv.org/abs/2310.03128
Most LLMs struggle to choose among similar tools. *Cite for:* motivating a harness with few tools.

**API-Bank: A Comprehensive Benchmark for Tool-Augmented LLMs** — Li, Zhao, Yu, et al., 2023, EMNLP 2023; arXiv:2304.08244. https://arxiv.org/abs/2304.08244
An executable benchmark with an error analysis. *Cite for:* failure categories.

**ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs** — Qin, Liang, Ye, et al., 2024, ICLR 2024; arXiv:2307.16789. https://arxiv.org/abs/2307.16789
ToolBench, DFSDT and ToolEval. *Cite for:* the trajectory dataset and pass-rate judging.

**MINT: Evaluating LLMs in Multi-turn Interaction with Tools and Language Feedback** — Wang, Wang, Liu, et al., 2023, ICLR 2024; arXiv:2309.10691. https://arxiv.org/abs/2309.10691
Single-turn strength does not predict multi-turn ability, and SIFT/RLHF often hurt multi-turn. *Cite for:* choosing instruct checkpoints.

**AgentBench: Evaluating LLMs as Agents** — Liu, Yu, Zhang, et al., 2023, ICLR 2024; arXiv:2308.03688. https://arxiv.org/abs/2308.03688
Open models of 70B or less lag, mainly through instruction-following failures. *Cite for:* standard agent benchmark background.

**GAIA: a benchmark for General AI Assistants** — Mialon, Fourrier, Swift, et al., 2023, ICLR 2024; arXiv:2311.12983. https://arxiv.org/abs/2311.12983
Humans score 92% and GPT-4 with plugins 15%. *Cite for:* task choice (likely too hard for your sizes).

**WebArena: A Realistic Web Environment for Building Autonomous Agents** — Zhou, Xu, Zhu, et al., 2023, ICLR 2024; arXiv:2307.13854. https://arxiv.org/abs/2307.13854
The best GPT-4 agent reaches 14.41% against 78.24% for humans. *Cite for:* scope boundaries.

**OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments** — Xie, Zhang, Chen, et al., 2024, NeurIPS 2024 D&B; arXiv:2404.07972. https://arxiv.org/abs/2404.07972
The best model reaches 12.24% against 72.36% for humans. *Cite for:* out-of-scope multimodal tasks.

**Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces** — Merrill, Shaw, Carlini, et al., 2026, ICLR 2026; arXiv:2601.11868. https://arxiv.org/abs/2601.11868
Frontier agents resolve under 65% and smaller models about 15%. *Cite for:* an upper-end reference.

**Evaluating Test-Time Scaling of General LLM Agents** — Li, Ming, Setlur, et al., 2026, NeurIPS 2026; arXiv:2602.18998. https://arxiv.org/abs/2602.18998
General multi-domain setups lower scores, and more compute does not reliably help. *Cite for:* support for a focused, short-context harness.

**Towards a Science of AI Agent Reliability** — Rabanser, Kapoor, Kirgis, et al., 2026, arXiv:2602.16666. https://arxiv.org/abs/2602.16666
Twelve reliability metrics; capability gains brought little reliability gain. *Cite for:* operationalizing "reliable".

**Consistency as a Testable Property: Statistical Methods to Evaluate AI Agent Reliability** — Raj, Orkat, Mukherjee, et al., 2026, NeurIPS 2026; arXiv:2605.10516. https://arxiv.org/abs/2605.10516
Trajectory-level metrics are more diagnostic than pass@1. *Cite for:* stability statistics.

**ReliabilityBench: Evaluating LLM Agent Reliability Under Production-Like Stress Conditions** — Aayush Gupta, 2026, arXiv:2601.06112. https://arxiv.org/abs/2601.06112
pass^k, perturbations and fault injection; ReAct beats Reflexion under stress. *Cite for:* a reliability method template.

**Establishing Best Practices for Building Rigorous Agentic Benchmarks** — Zhu, Jin, Pruksachatkun, et al., 2025, NeurIPS 2025 D&B; arXiv:2507.02825. https://arxiv.org/abs/2507.02825
Flaws such as tau-bench counting empty responses as success can misstate performance up to 100%. *Cite for:* auditing your grader, especially for degenerate tiny-model outputs.

**AI Agents That Matter** — Kapoor, Stroebl, Siegel, Nadgir & Narayanan, 2024, arXiv:2407.01502. https://arxiv.org/abs/2407.01502
Argues for joint accuracy-cost optimization and holdout sets. *Cite for:* reporting cost, and using simple baselines.

**Holistic Agent Leaderboard: The Missing Infrastructure for AI Agent Evaluation** — Kapoor, Stroebl, Kirgis, et al., 2025, arXiv:2510.11977. https://arxiv.org/abs/2510.11977 **[overlap: partial]**
Scaffold choice changes results, and scaffolds can fail silently. *Cite for:* fixing each harness across sizes and auditing logs.

**The Double Measurement Confound in Agent Benchmarks: De-Scaffolding, Ground-Truth Scoring, and Reliability Beyond the Mean** — Zhang, Motaali, Dinh, et al., 2026, arXiv:2609.09218. https://arxiv.org/abs/2609.09218
Fixed scaffolds make execution-critical decisions, and shape-based scorers mislead. *Cite for:* defining which decisions the harness makes vs the model.

**Silent Instrument Errors Reorder Agent Leaderboards** — Yangze Liu, 2026, arXiv:2611.04399. https://arxiv.org/abs/2611.04399
A 13-point gap came mostly from ungraded episodes. *Cite for:* reporting the graded fraction per harness.

**Prompt Sensitivity in Tool-Augmented Model Comparisons** — Modrzejewski & Radzikowski, 2026, arXiv:2610.31148. https://arxiv.org/abs/2610.31148
Tools widen sensitivity to wording in line with how often models call them. *Cite for:* multiple wordings per cell, and reporting call frequency.

**Beyond Leaderboards: Tokenomics of Agentic Small Language Model Ensembles** — Skurikhin, Taylor & DeBardeleben, 2026, ACM CAIS RLEval workshop; arXiv:2610.00954. https://arxiv.org/abs/2610.00954
An SLM ensemble reaches 97.34% on IFEval at lower cost. *Cite for:* reporting tokens, latency and cost.

**Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations** — Evan Miller, 2024, arXiv:2411.00640. https://arxiv.org/abs/2411.00640
Paired comparisons, clustered errors and power analysis. *Cite for:* the paired harness A vs B design.

**Position: Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints** — Bowyer, Aitchison & Ivanova, 2025, ICML 2025 (position, spotlight); arXiv:2503.01747. https://arxiv.org/abs/2503.01747
CLT error bars underestimate uncertainty on small benchmarks. *Cite for:* using Bayesian, Wilson or exact intervals.

**Quantifying Variance in Evaluation Benchmarks** — Madaan, Singh, Schaeffer, et al., 2024, arXiv:2406.10229. https://arxiv.org/abs/2406.10229
Seed variance can swamp small differences. *Cite for:* repeated seeds and confidence intervals.

**Measuring AI Ability to Complete Long Software Tasks** — Kwa, West, Becker, et al., 2025, NeurIPS 2025; arXiv:2503.14499. https://arxiv.org/abs/2503.14499
The 50% task-completion time horizon. *Cite for:* logistic success-vs-task-length fits.

### 2.6 Failure modes

**Feedback That Backfires: Why Small Language Model Agents Repeat the Call They Just Watched Fail** — Esmail Gumaan, 2026, arXiv:2608.23651. https://arxiv.org/abs/2608.23651 **[overlap: partial]**
In 135M-1.7B models, echoing a failed call makes repeating it more likely; describing the failure removes about 76% of the effect, and "do not repeat" instructions do not help. *Cite for:* how the stripped harness should report errors.

**The Parser Is Part of the Agent: Auditing Silent Tool-Call Repair in Small Language Models** — Kompally & Sethuraman, 2026, NeurIPS 2026 SLM-Agents workshop. https://openreview.net/forum?id=9YqUp3TVCg **[overlap: partial]**
Silent repair raised Qwen2.5-1.5B greedy success from 7/40 to 26/40 but did not change Qwen3-1.7B. Giving `finish` one required argument cut violations from 93% to 0%. *Cite for:* fixing and reporting the parse and repair policy.

**What Stops a Small Language Model From Driving a Database Agent** — Bozoglan, Gundogdu, Kaya & Sirin, 2026, arXiv:2609.21341. https://arxiv.org/abs/2609.21341 **[overlap: partial]**
8,199 runs of 39 local models: transport failures dominate, logging arguments exposed server defects, and an unbounded context used 51 GB of RAM. *Cite for:* logging arguments, capping context, and auditing the harness.

**LongFuncEval: Measuring the effectiveness of long context models for function calling** — Kate, Pedapati, Basu, et al., 2025, arXiv:2505.10570. https://arxiv.org/abs/2505.10570 **[overlap: partial]**
Accuracy drops 7-85% as tools grow and 7-91% as responses lengthen (8B-70B models). *Cite for:* core evidence that more tools and context hurt.

**Same Task, More Tokens: the Impact of Input Length on the Reasoning Performance of Large Language Models** — Levy, Jacoby & Goldberg, 2024, ACL 2024; arXiv:2402.14848. https://arxiv.org/abs/2402.14848
Reasoning degrades at lengths far below the context limit. *Cite for:* harness tokens hurting reasoning.

**Large Language Models Can Be Easily Distracted by Irrelevant Context** — Shi, Chen, Misra, et al., 2023, ICML 2023; arXiv:2302.00093. https://arxiv.org/abs/2302.00093
Irrelevant information sharply lowers accuracy. *Cite for:* unused tools as distractors.

**Lost in the Middle: How Language Models Use Long Contexts** — Liu, Lin, Hewitt, et al., 2023, TACL 2024; arXiv:2307.03172. https://arxiv.org/abs/2307.03172
Information in the middle of the context is used worst. *Cite for:* tool specs buried in long prompts.

**How Many Instructions Can LLMs Follow at Once?** — Jaroslawicz, Whiting, Shah & Maamari, 2025, NeurIPS 2025 workshop; arXiv:2507.11538. https://arxiv.org/abs/2507.11538
Even the best models reach only 68% at 500 instructions, with degradation patterns that depend on size. *Cite for:* the cost of rule-heavy prompts.

**Instruction Capacity: Behavior and Degradation of Language Models under Controlled Load** — Hennadii Kutomanov, 2026, arXiv:2610.36095. https://arxiv.org/abs/2610.36095
GPT-4o mini can hold about 37-38 rules at 0.95 correctness. *Cite for:* a method you could run at each size.

**Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design** — Sclar, Choi, Tsvetkov & Suhr, 2023, ICLR 2024; arXiv:2310.11324. https://arxiv.org/abs/2310.11324
Formatting changes swing accuracy up to 76 points. *Cite for:* reporting ranges over prompt variants.

**Does Prompt Formatting Have Any Impact on LLM Performance?** — He, Rungta, Koleczek, et al., 2024, arXiv:2411.10541. https://arxiv.org/abs/2411.10541
GPT-3.5 varies up to 40% by template, while GPT-4 is more robust. *Cite with caution for:* format sensitivity.

**ProSA: Assessing and Understanding the Prompt Sensitivity of LLMs** — Zhuo, Zhang, Fang, et al., 2024, Findings of EMNLP 2024; arXiv:2410.12405. https://arxiv.org/abs/2410.12405
Larger models are generally more robust, but Qwen1.5 7B/20B/72B show similar sensitivity. *Cite for:* size alone not reducing sensitivity within a family.

**Tool Preferences in Agentic LLMs are Unreliable** — Faghih, Wang, Cheng, et al., 2025, EMNLP 2025; arXiv:2505.18135. https://arxiv.org/abs/2505.18135
Description edits make GPT-4.1 and Qwen2.5-7B choose a tool over 10x more often. *Cite for:* holding description wording constant across arms.

**The Danger of Overthinking: Examining the Reasoning-Action Dilemma in Agentic Tasks** — Cuadron, Li, Ma, et al., 2025, arXiv:2502.08235. https://arxiv.org/abs/2502.08235
Overthinking correlates with lower success; native function calling is suggested as a fix. *Cite for:* a failure taxonomy.

**The Reasoning Trap: How Enhancing LLM Reasoning Amplifies Tool Hallucination** — Yin, Sha, Cui, Meng & Li, 2025, ACL 2026; arXiv:2510.22977. https://arxiv.org/abs/2510.22977
Stronger reasoning raises tool hallucination. *Cite for:* treating thinking on vs off as a controlled factor.

**ThinkBrake: Efficient Reasoning via Log-Probability Margin Guided Decoding** — Song, Oh, Lee, Jo & Jo, 2025, arXiv:2510.00546 (v1 title "Mitigating Overthinking in Tool Reasoning"). https://arxiv.org/abs/2510.00546
In v1, small reasoning models overwrite correct tool arguments; oracle stopping raises BFCL accuracy from 85.8% to 94.2%. *Cite for:* capping or disabling thinking.

**Don't Overthink, Don't Underthink: Toward Adaptive Reasoning in Agentic AI** — Mia & Amini, 2026, arXiv:2608.26442. https://arxiv.org/abs/2608.26442
Over- and under-reasoning on MATH-500 and GAIA (correlational only). *Cite for:* treating the reasoning budget as a variable.

**Inverse Scaling in Test-Time Compute** — Gema, Hägele, Chen, et al., 2025, TMLR; arXiv:2507.14417. https://arxiv.org/abs/2507.14417
Longer reasoning lowers accuracy when distractors are present. *Cite for:* background.

**Why Do Multi-Agent LLM Systems Fail?** — Cemri, Pan, Yang, et al., 2025, NeurIPS 2025 D&B; arXiv:2503.13657. https://arxiv.org/abs/2503.13657
MAST: 14 failure modes, with human inter-annotator kappa of 0.88. *Cite for:* labels such as step repetition and missed termination.

**Where LLM Agents Fail and How They can Learn From Failures** — Zhu, Liu, Li, et al., 2025, ICML 2026 (as AgentDebug); arXiv:2509.25370. https://arxiv.org/abs/2509.25370
A module-level error taxonomy. *Cite for:* separating action and format errors from planning errors.

**Which Agent Causes Task Failures and When? On Automated Failure Attribution of LLM Multi-Agent Systems** — Zhang, Yin, Zhang, et al., 2025, ICML 2025; arXiv:2505.00212. https://arxiv.org/abs/2505.00212
The best attribution identifies the failing step only 14.2% of the time. *Cite for:* preferring deterministic, rule-based failure labels.

**TRAIL: Trace Reasoning and Agentic Issue Localization** — Deshpande, Gangal, Mehta, et al., 2025, arXiv:2505.08638. https://arxiv.org/abs/2505.08638
The best LLM scores 11% at debugging traces. *Cite for:* not trusting judge-based localization.

**When Agents Do Not Stop: Uncovering Infinite Agentic Loops in LLM Agents** — Hou, Wang, Zhao & Wang, 2026, arXiv:2607.01641. https://arxiv.org/abs/2607.01641
Confirmed 68 infinite-loop failures in 47 projects. *Cite for:* identical step caps in both harnesses.

**Loud Failures, Quiet Failures: Fault Detection and Recovery in Tool-Using Language Model Agents** — Obada Kraishan, 2026, arXiv:2610.10062. https://arxiv.org/abs/2610.10062
Agents flag explicit errors 91.3% of the time but plausible-wrong values only 58.8%; fault-free reruns match only 63.3%. *Cite for:* typed errors, and the need for repeated seeds.

**Exploring Autonomous Agents: A Closer Look at Why They Fail When Completing Tasks** — Lu, Li & Huo, 2025, ASE 2025 NIER; arXiv:2508.13143. https://arxiv.org/abs/2508.13143
Three frameworks reach about 50% completion, with a three-tier taxonomy. *Cite for:* a small framework-comparison precedent.

**Why Agentic Workflows Fail: A Taxonomy Derived from Literature and Empirical Data** — Li, Bahsoon & Chen, 2026, arXiv:2610.17418. https://arxiv.org/abs/2610.17418
Attributes failures to the model, orchestration, tools or infrastructure. *Cite for:* model vs harness attribution.

**Dependable Long-Horizon LLM Agents: A Trajectory-Centered Empirical Study…** — Wang, Wen, Zhang & Jiao, 2026, arXiv:2611.13254. https://arxiv.org/abs/2611.13254
Faults enter early; in 45% of one corpus the harness emitted a fabricated final answer. *Cite for:* checking the harness's own success signal.

### 2.7 Constrained decoding

**The Constraint Tax: Measuring Validity-Correctness Tradeoffs in Structured Outputs for Small Language Models** — Jaideep Ray, 2026, arXiv:2605.26128. https://arxiv.org/abs/2605.26128 **[overlap: partial]**
Qwen2.5-1.5B fell from 91.5% to 48.0% on tool calls under a hard schema. The paper proposes "reason free, constrain late". *Cite for:* a key warning for the strict arm.

**Constrained Decoding Eliminates Structural Failures in Small LLMs but Reveals a Scale-Dependent Semantic Gap** — Akash Chavan, 2026, arXiv:2609.23742. https://arxiv.org/abs/2609.23742 **[overlap: partial]**
At 0.6-4B, schema validity goes to 100%, but a semantic gap that depends on scale remains. *Cite for:* predicting the semantic floor.

**StructureBench: A Unified Benchmark Suite for Multi-Scenario Structured Generation Tasks with On-Device Models** — Xiong, Xu, Chen, et al., 2026, IJCAI 2026. https://www.ijcai.org/proceedings/2026/0267.pdf **[overlap: partial]**
At 0.5-8B, constrained decoding enforces syntax but can hurt smaller models or complex grammars. *Cite for:* choosing a framework and keeping the grammar simple.

**Repair, Not Improvement: Decomposing Constrained Decoding in Tool-Call Abstention** — Janghoon Lee, 2026, arXiv:2608.13959. https://arxiv.org/abs/2608.13959 **[overlap: partial]**
Grammars over tool names lowered abstention accuracy in 4 of 6 cells; most "repairs" only restored parseable output. *Cite for:* adding an explicit finish or abstain action.

**Don't Fine-Tune, Decode: Syntax Error-Free Tool Use via Constrained Decoding** — Zhang, Chen, Li & Wang, 2023, arXiv:2310.07075. https://arxiv.org/abs/2310.07075 **[overlap: partial]**
FSM-constrained decoding raised Mistral-Instruct from 0% to 52%. *Cite for:* constrained decoding standing in for fine-tuning.

**Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models** — Tam, Wu, Tsai, et al., 2024, EMNLP 2024 Industry; arXiv:2408.02442. https://arxiv.org/abs/2408.02442
Format restrictions reduce reasoning; converting natural language to the format afterwards helps. *Cite for:* the main counterpoint, and a possible third arm.

**Capacity, Not Format: Rethinking Structured Reasoning Failures** — Hengxin Fan, 2026, arXiv:2606.09410. https://arxiv.org/abs/2606.09410 **[overlap: partial]**
The JSON penalty depends on spare capacity (Haiku −36.2 pp), and delayed structure recovers most of it (closed models). *Cite for:* "think first, format later", and generous token budgets.

**CRANE: Reasoning with constrained LLM generation** — Banerjee, Suresh, Ugare, Misailovic & Singh, 2025, ICML 2025; arXiv:2502.09061. https://arxiv.org/abs/2502.09061
Alternating unconstrained and constrained generation gains up to 10 pp. *Cite for:* a free reasoning span followed by a constrained action.

**The Hidden Cost of Structured Generation in LLMs: Draft-Conditioned Constrained Decoding** — Reddy, Walker, Ide & Bedi, 2026, arXiv:2603.03305. https://arxiv.org/abs/2603.03305
Drafting first raised a 1B model on GSM8K from 15.2% to 39.0%. *Cite for:* the "projection tax" on small models.

**When Correct Isn't Usable: Improving Structured Output Reliability in Small Language Models** — Galeone, Park, Ettorre & Ligorio, 2026, arXiv:2605.02363. https://arxiv.org/abs/2605.02363
Naive prompting gives 0% usable output, and constrained decoding adds 3.6-8.2x latency (7-9B models). *Cite for:* prompt vs grammar enforcement.

**Decoupling Task-Solving and Output Formatting in LLM Generation** — Deng, Kung & Peng, 2026, ACL 2026; arXiv:2510.03595. https://arxiv.org/abs/2510.03595
Format rules in the prompt hurt; Deco-G moves format enforcement into decoding. *Cite for:* separating prompt length from the decoding constraint.

**Grammar-Aligned Decoding** — Park, Wang, Berg-Kirkpatrick, Polikarpova & D'Antoni, 2024, NeurIPS 2024; arXiv:2405.21047. https://arxiv.org/abs/2405.21047
Grammar-constrained decoding distorts the model's distribution; ASAp corrects it. *Cite for:* theory of quality loss.

**Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning** — Geng, Josifoski, Peyrard & West, 2023, EMNLP 2023; arXiv:2305.13971. https://arxiv.org/abs/2305.13971
Constrained LMs sometimes beat fine-tuned models. *Cite for:* the foundation of the strict arm.

**JSONSchemaBench: A Rigorous Benchmark of Structured Outputs for Language Models** — Geng, Cooper, Moskal, et al., 2025, ICML 2025 ES-FoMo workshop; arXiv:2501.10868. https://arxiv.org/abs/2501.10868
Compares six constrained-decoding frameworks, including llama.cpp and XGrammar. *Cite for:* justifying your backend choice.

**Efficient Guided Generation for Large Language Models** — Willard & Louf, 2023, arXiv:2307.09702. https://arxiv.org/abs/2307.09702
FSM-indexed guided generation (Outlines). *Cite for:* Outlines.

**XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models** — Dong, Ruan, Cai, et al., 2024, MLSys 2025; arXiv:2411.15100. https://arxiv.org/abs/2411.15100
Near-zero-overhead CFG decoding. *Cite for:* the backend, and its low cost.

**XGrammar-2: Dynamic and Efficient Structured Generation Engine for Agentic LLMs** — Li, Dong, Wang, et al., 2026, ACM CAIS 2026; arXiv:2601.04426. https://arxiv.org/abs/2601.04426
Tag-triggered grammar switching for tool calls. *Cite for:* free text followed by a constrained tool call.

**SGLang: Efficient Execution of Structured Language Model Programs** — Zheng, Yin, Xie, et al., 2023, NeurIPS 2024; arXiv:2312.07104. https://arxiv.org/abs/2312.07104
RadixAttention prefix reuse plus fast FSM decoding. *Cite for:* the serving stack, and cheap repeated long prompts (a cost confound).

### 2.8 Quantization and local deployment

**Can Compressed LLMs Truly Act? An Empirical Evaluation of Agentic Capabilities in LLM Compression** — Dong, Tang, Liu, et al., 2025, ICML 2025; arXiv:2505.19433. https://arxiv.org/abs/2505.19433
4-bit keeps tool use within a 1-3% drop but cuts real-world application accuracy by 10-15%. *Cite for:* justifying quantization.

**Flat Score, Amplified Failures: How the Error Budget Masks Damage in Quantized LLM Agents** — Jang, Yang, Lim & Park, 2026, arXiv:2607.27275. https://arxiv.org/abs/2607.27275
4-bit amplifies tool-name hallucination up to 2.5x while task scores look flat. *Cite for:* per-step error rates and strict error budgets.

**Quantization Effects on Tool-Failure Recovery Vary Across Prompts and Evaluation Designs** — Yuhe Hu, 2026, NeurIPS 2026 SLM-Agents workshop; arXiv:2610.07781. https://arxiv.org/abs/2610.07781 **[overlap: partial]**
The prompt and parser strictness can reverse 8-bit vs 4-bit conclusions (+28.3 to −15.0). *Cite for:* an explicit parser policy. This workshop is also a likely venue for your paper.

**Quantization Thresholds Replicate, Failure Modes Do Not: A Three-Model Study of Agentic Tool Use in Polish from 8-bit to 2-bit** — Jakub Prejzner, 2026, arXiv:2609.32042. https://arxiv.org/abs/2609.32042
All models collapse between 3-bit and 2-bit. *Cite for:* staying at 4-bit or higher.

**Quantization Hurts Reasoning? An Empirical Study on Quantized Reasoning Models** — Liu, Sun, Zhang, et al., 2025, COLM 2025; arXiv:2504.04823. https://arxiv.org/abs/2504.04823
Smaller models degrade more at low bits; W8A8 and W4A16 are near-lossless. *Cite for:* higher precision for the smallest rungs.

**The case for 4-bit precision: k-bit Inference Scaling Laws** — Dettmers & Zettlemoyer, 2022, ICML 2023; arXiv:2212.09720. https://arxiv.org/abs/2212.09720
4-bit is almost universally optimal for a fixed bit budget (zero-shot, older models). *Cite for:* memory-budget trade-offs.

**Scaling Laws for Precision** — Kumar, Ankner, Spector, et al., 2024, ICLR 2025; arXiv:2411.04330. https://arxiv.org/abs/2411.04330
Over-trained models degrade more under post-training quantization. *Cite for:* why heavily trained tiny models may be fragile.

**Compressing LLMs: The Truth is Rarely Pure and Never Simple** — Jaiswal, Gan, Du, et al., 2023, ICLR 2024; arXiv:2310.01382. https://arxiv.org/abs/2310.01382
Perplexity misses capability loss, and quantization beats pruning. *Cite for:* evaluating on the actual task.

**GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers** — Frantar, Ashkboos, Hoefler & Alistarh, 2022, ICLR 2023; arXiv:2210.17323. https://arxiv.org/abs/2210.17323
*Cite for:* GPTQ checkpoints.

**AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration** — Lin, Tang, Tang, et al., 2023, MLSys 2024; arXiv:2306.00978. https://arxiv.org/abs/2306.00978
*Cite for:* AWQ checkpoints.

**Efficient Memory Management for Large Language Model Serving with PagedAttention** — Kwon, Li, Zhuang, et al., 2023, SOSP 2023; arXiv:2309.06180. https://arxiv.org/abs/2309.06180
*Cite for:* vLLM serving.

**AgentServe: Algorithm-System Co-Design for Efficient Agentic AI Serving on a Consumer-Grade GPU** — Zhang, Yan, Yang & Yuan, 2026, IEEE TC (accepted); arXiv:2603.10342. https://arxiv.org/abs/2603.10342
Long system prompts drive costly cold prefills on consumer GPUs. *Cite for:* the latency cost of a full harness.

### 2.9 Surveys and position papers

**Small Language Models are the Future of Agentic AI** — Belcak, Heinrich, Diao, et al., 2025, arXiv:2506.02153 (v3 Sep 2026). https://arxiv.org/abs/2506.02153
NVIDIA position paper with an LLM-to-SLM conversion algorithm. *Cite for:* introduction, and motivating the extension.

**Stop Comparing LLM Agents Without Disclosing the Harness** — Zhang, Wang, Ge, et al., 2026, arXiv:2605.23950. https://arxiv.org/abs/2605.23950 **[overlap: partial]**
The harness can matter more than the model (frontier only); proposes a disclosure standard. *Cite for:* treating the harness as a factor, and a disclosure checklist.

**From Question Answering to Task Completion: A Survey on Agent System and Harness Design** — Guo, Hao, Wang, et al., 2026, arXiv:2606.20683. https://arxiv.org/abs/2606.20683
A six-part breakdown of harness responsibilities. *Cite for:* terminology.

**A Comprehensive Survey of Agent Distillation across Models, Artifacts, and Harnesses** — Luo, Wang, Li, et al., 2026, arXiv:2609.36630. https://arxiv.org/abs/2609.36630
*Cite for:* framing the weights vs harness levers.

**Small Language Models for Agentic Systems: A Survey of Architectures, Capabilities, and Deployment Trade offs** — Sharma & Mehta, 2025, arXiv:2510.03847. https://arxiv.org/abs/2510.03847
SLM-default design; schema validity rate and cost per successful task as metrics. *Cite for:* supporting metrics.

**Tool Learning with Large Language Models: A Survey** — Qu, Dai, Wei, et al., 2024, Frontiers of CS; arXiv:2405.17935. https://arxiv.org/abs/2405.17935
Four stages of tool learning. *Cite for:* sorting failures by stage.

**Survey on Evaluation of LLM-based Agents** — Yehudai, Eden, Li, et al., 2025, Findings of ACL 2025; arXiv:2503.16416. https://arxiv.org/abs/2503.16416
Names cost-efficiency as an evaluation gap. *Cite for:* evaluation framing.

**Small Language Models (SLMs) Can Still Pack a Punch: A survey (updated 2026)** — Gupta, Thomas, Asnani, et al. (v2), 2025/2026, arXiv:2501.05465. https://arxiv.org/abs/2501.05465
Defines SLMs as 1-8B, with an "effective size" notion. *Cite for:* the size range.

**What is the Role of Small Models in the LLM Era: A Survey** — Chen & Varoquaux, 2024, arXiv:2409.06857. https://arxiv.org/abs/2409.06857
*Cite for:* the resource-constrained motivation.

**A Survey of Small Language Models** — Nguyen, Shen, Aponte, et al., 2024, arXiv:2410.20011. https://arxiv.org/abs/2410.20011
*Cite for:* compression background.

**A Comprehensive Survey of Small Language Models in the Era of Large Language Models…** — Wang, Zhang, Zhang, et al., 2024/2025, ACM TIST 16(6); arXiv:2411.03350. https://arxiv.org/abs/2411.03350
Bounds the SLM range below by the minimum size at which emergent abilities appear. *Cite for:* defining the size floor.

**Small Language Models: Survey, Measurements, and Insights** — Lu, Li, Cai, et al., 2024, arXiv:2409.15790. https://arxiv.org/abs/2409.15790
Measures 70 SLMs (100M-5B) including on-device latency. *Cite for:* the sub-5B regime.

**On-Device Language Models: A Comprehensive Review** — Xu, Li, Chen, et al., 2024, arXiv:2409.00088. https://arxiv.org/abs/2409.00088
*Cite for:* local deployment context.

**Adaptive and Resource-efficient Agentic AI Systems for Mobile and Embedded Devices: A Survey** — Liu, Wu, Xu, et al., 2025, arXiv:2510.00078. https://arxiv.org/abs/2510.00078
*Cite for:* agents on the edge.

**LLM-Based Agents on the Edge: A Survey of Privacy, Scalability, Heterogeneity, and Autonomy** — Agrawal & Mayer, 2026, IJCAI 2026 Survey Track. https://www.ijcai.org/proceedings/2026/858
*Cite for:* a peer-reviewed motivation for local agents.

**Emergent Abilities in Large Language Models: A Survey** — Berti, Giorgi & Kasneci, 2025, arXiv:2503.05788. https://arxiv.org/abs/2503.05788
Covers how quantization and prompting affect emergence. *Cite for:* emergence background.

**Prompt Compression for Large Language Models: A Survey** — Li, Liu, Su & Collier, 2024/2025, NAACL 2025; arXiv:2410.12388. https://aclanthology.org/2025.naacl-long.368/
*Cite for:* the prompt-length axis.

### 2.10 Other

**Qwen2.5 Technical Report** — Qwen Team (Yang, Yang, Zhang, Hui, et al.), 2024, arXiv:2412.15115. https://arxiv.org/abs/2412.15115
Open sizes are 0.5B, 1.5B, 3B, 7B, 14B, 32B and 72B. *Cite for:* the model family if you use a Qwen2.5 ladder.

**Qwen3 Technical Report** — An Yang et al. (Qwen Team), 2025, arXiv:2505.09388. https://arxiv.org/abs/2505.09388
Dense sizes are 0.6B, 1.7B, 4B, 8B, 14B and 32B; it has a thinking/non-thinking switch, and agent ability is trained in RL. *Cite for:* the model family if you use a Qwen3 ladder, and the thinking-mode control.

**SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model** — Ben Allal, Lozhkov, Bakouch, et al., 2025, arXiv:2502.02737. https://arxiv.org/abs/2502.02737
*Cite for:* a second sub-2B family for a robustness check.

**OrchSLM: Probing the Dynamics of Small Language Model Orchestration** — Zhang & Yao, 2026, arXiv:2609.13470. https://arxiv.org/abs/2609.13470
Small models struggle with interaction-heavy strategies. *Cite for:* minor support for less interactive control.

**Should SLMs be in the Driver's Seat? A Study of Local Models as Interpreters in Cloud-Written Agent Programs** — Radovič, Canini & Pejović, 2026, NeurIPS 2026 workshop; arXiv:2610.14209. https://arxiv.org/abs/2610.14209 **[overlap: partial]**
Narrow SLM interpretation calls improve AppWorld success up to 14.9 pp. *Cite for:* an alternative way to simplify the SLM's role.

**You Don't Need Prompt Engineering Anymore: The Prompting Inversion** — Imran Khan, 2025, arXiv:2510.22251. https://arxiv.org/abs/2510.22251
Constraints help mid-tier models but hurt the strongest (GSM8K, closed models). *Cite for:* conceptual motivation only.

**Scaling Test-time Compute for LLM Agents** — Zhu, Li, Wu, et al., 2025, arXiv:2506.12928. https://arxiv.org/abs/2506.12928
*Cite for:* agent test-time baselines.

**Agentic Test-Time Scaling for WebAgents** — Lee, Erdogan, John, et al., 2026, arXiv:2602.12276. https://arxiv.org/abs/2602.12276
*Cite for:* per-step voting and vote entropy as confidence.

**Thinking vs. Doing: Agents that Reason by Scaling Test-Time Interaction** — Shen, Bai, Zhang, et al., 2025, NeurIPS 2025; arXiv:2506.07976. https://arxiv.org/abs/2506.07976
*Cite for:* favouring short act-observe loops.

**FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance** — Chen, Zaharia & Zou, 2023/2024, TMLR; arXiv:2305.05176. https://arxiv.org/abs/2305.05176
*Cite for:* cascades in the discussion.

**RouteLLM: Learning to Route LLMs with Preference Data** — Ong, Almahairi, Wu, et al., 2024/2025, ICLR 2025; arXiv:2406.18665. https://arxiv.org/abs/2406.18665
*Cite for:* routing.

**Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing** — Ding, Mallick, Wang, et al., 2024, ICLR 2024; arXiv:2404.14618. https://arxiv.org/abs/2404.14618
*Cite for:* small-vs-large routing for edge deployment.

---

## 3. Must-cite core (top 15, ranked)

1. **Harness Leverage Across Model Size** (2611.21407): the closest prior grid. Define your novelty against it.
2. **It's Not the Capability** (2605.26731): a harness-strictness × capability grid that already includes 2-3B models, and shows the family confound.
3. **Mingbird** (2610.02001): a lean, completion-checked harness against general harnesses on local small models.
4. **Better Harnesses, Smaller Models** (2607.08938): harness adaptation closes the SLM gap; a failure-to-adaptation taxonomy.
5. **It's Not the Size** (2605.12129): harness structure vs size at 2-3B; a thin wrapper can hurt.
6. **EffGen** (2602.00887): prompt optimization helps 1.5B far more than 32B.
7. **AgentFloor** (2605.00334): a tool-use size floor from 0.27B to 32B with a fixed harness.
8. **Rethinking Scale** (2604.19299): a same-family Qwen ladder across agent paradigms.
9. **How Much Do Structural Tools Help Small Coding Agents?** (2610.33958): a pre-registered single-family size × tool grid with a placebo arm.
10. **Grow the Harness, Not the Context** (2609.26760): a structured harness prevents collapse at 4B.
11. **The Constraint Tax** (2605.26128): strict schemas can halve sub-2B tool-call accuracy.
12. **NLT Replication** (2607.03953): format looseness helps smaller models most.
13. **What Does a Harness Buy? Tokens, Mostly** (2610.04433): the counter-hypothesis for capable models, and rerun variance.
14. **τ-bench** (2406.12045): pass^k as the definition of "reliably completes".
15. **Distilling LLM Agent into Small Models** (2505.17612): the baseline for the LoRA/distillation extension at 0.5-3B.

**Next tier:** BFCL (ICML 2025); LongFuncEval (2505.10570); *Are Emergent Abilities a Mirage?* (2304.15004); Harness-Zero (2609.24974); DCAS (2608.06113); Harness-Aware Distillation (2610.02858); *Feedback That Backfires* (2608.23651); *The Parser Is Part of the Agent* (OpenReview 9YqUp3TVCg); *When Agents Fail to Act* (2601.16280); the Bowyer et al. CLT position paper (2503.01747).

---

## 4. Suggested task and benchmark for the study

**First, fix the model ladder.** The planned sizes (0.5B, 1.5B, 3B, 4B, 8B) mix two Qwen generations. Qwen2.5 has 0.5B, 1.5B, 3B and 7B; Qwen3 has 0.6B, 1.7B, 4B and 8B. That breaks "size is the only variable" (flagged in the Qwen2.5 and Qwen3 report notes). Pick one family:
- **Qwen3: 0.6, 1.7, 4, 8B.** This matches CAREFUL-Bench, SFT-or-RL, Data Turnstile, APTBench and the structural-tools study, so you can compare directly. Control the thinking switch.
- **Qwen2.5: 0.5, 1.5, 3, 7B.** This matches Rethinking Scale, StepGate, Agent Distillation and the Constraint Tax.

Use the **same precision on every rung**. The literature shows the smallest models are hurt most by low bits (2504.04823, 2411.04330), and collapse sets in below 4-bit (2609.32042). 8-bit, or even BF16, fits all rungs up to 8B on 24 GB. Avoid the mixed Q8/Q4 setup that the ladder paper (2611.21407) is limited by.

**Primary task: BFCL v3 multi-turn, scored with a state-based replay.** Reasons:
- It is deterministic, executable and runs locally with no user-simulator LLM competing for VRAM.
- Prior results exist in exactly your range: CAREFUL-Bench covers 11 open models from 0.6B to 8B including the Qwen3 ladder; StepGate reports 1.5B vs 7B multi-turn; TinyLLM covers BFCL size tiers.
- CAREFUL-Bench's judge-free replay scorer adds waste and safety measures.

**Realism check: τ²-bench in no-user mode** (2506.07982). It is a realistic customer-service tool-use task, its pass^k metric defines reliability (2406.12045), Mingbird reports τ²-bench results, and Data Turnstile reports Qwen3 0.6B and 1.7B telecom numbers. If you have VRAM to spare, add the full user-simulator mode.

**Alternative: a deterministic artifact-task suite.** This is the style used by AgentFloor (released harness and corpus) and the ladder paper, if you prefer file-producing tasks. Note that you would then be closest to 2611.21407.

**Factorized harness arms.** Make each ingredient switchable so you can tell which one moves the floor:
- **Tool count:** many vs few. Hold description wording constant (2505.18135, 2602.18914).
- **Prompt length:** long vs short.
- **Output format:** free-form ReAct/JSON vs grammar-constrained, plus a "reason free, constrain late" variant (2605.26128, 2502.09061, 2603.03305).
- **Fixed for every arm:**
  - one parse/repair policy (OpenReview 9YqUp3TVCg);
  - the same step cap (2607.01641);
  - an explicit finish/abstain action (2608.13959);
  - typed error messages instead of echoing failed calls (2608.23651).

**Metrics and statistics:**
- **Reliability and the floor:** pass^k per cell, with the minimum reliable size defined by a pass^k threshold.
- **Partial credit near the floor:** progress rate (AgentBoard) or ToolSandbox milestones, plus continuous per-step measures (2304.15004). Use PassUntil-style heavy sampling for near-zero cells (2310.03262).
- **Separate the scores:** format validity apart from task success (2605.26128); Valid Completion Rate (2610.32483); the graded fraction for each harness (2611.04399).
- **Cost:** tokens and latency per cell.
- **Prompt robustness:** several prompt wordings per cell (2310.11324, 2610.31148).
- **Uncertainty:** repeated seeds (2610.04433, 2406.10229), paired harness comparisons (2411.00640), and Bayesian or exact intervals rather than CLT-based ones (2503.01747).
- **Grader audit:** check the grader against the Agentic Benchmark Checklist (2507.02825) so that empty outputs from tiny models are not scored as successes.
- **Floor estimate:** fit a sigmoid of success against log size for each harness and read off the floor shift (2405.10938, 2602.15327).

**For the LoRA extension:**
- **Method:** LoRA or QLoRA SFT on verified teacher trajectories collected in one harness (2609.17848, 2305.14314, 2504.03601). Prefer short trajectories for students of 1.5B or less (2502.12143).
- **Transfer test:** evaluate the tuned model in both harnesses to check for lock-in (2608.06113, 2501.01702).
- **Reporting:** state the floor shift in the "one size step" terms used by Agent Distillation (2505.17612).