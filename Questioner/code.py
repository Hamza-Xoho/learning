"""
╔══════════════════════════════════════════════════════════════════════╗
║  ARISE PIPELINE v2 — Patched after efficacy analysis                ║
║                                                                      ║
║  CRITICAL FIXES APPLIED:                                             ║
║  1. Inverted vagueness scorer (asks what's MISSING, not present)     ║
║  2. Mandatory Anchor phase (always runs, regardless of score)        ║
║  3. Structural format enforcement (bracketed sections, not rules)    ║
║  4. Anti-generic question check (must reference the specific idea)   ║
║  5. Hardened prompts with explicit "does NOT count" guards           ║
║                                                                      ║
║  ROOT CAUSE OF v1 FAILURE:                                           ║
║  The 3B model scored every idea 6/6 (fully specified) because RLHF  ║
║  sycophancy made it answer YES to every dimension check. This        ║
║  bypassed the Anchor, Reveal, and Imagine phases entirely,           ║
║  collapsing the pipeline into a single Scope-only system.            ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import subprocess
import time
import sys
import os
import json
import random
import re
from datetime import datetime
from openai import OpenAI

# ═══════════════════════════════════════════════════════════════════════
# SECTION 1: CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════

MODEL_ID = "mlx-community/Llama-3.2-3B-Instruct-4bit"
INPUT_FILE = "master_ideas.json"
OUTPUT_FILE = "ARISE_v2_Results.json"
LIVE_LOG_FILE = "ARISE_v2_Live_Log.txt"

# Temperature strategy
TEMP_DECISION = 0.0
TEMP_QUESTIONING = 0.6
TEMP_SYNTHESIS = 0.3
TEMP_SIMULATION = 0.7

# Token limits
MAX_TOKENS_DECISION = 200      # Increased: model now writes more in assessment
MAX_TOKENS_QUESTION = 250
MAX_TOKENS_SYNTHESIS = 500
MAX_TOKENS_SIMULATION = 200


# ═══════════════════════════════════════════════════════════════════════
# SECTION 2: FEW-SHOT EXAMPLE POOL (unchanged from v1 — these worked)
# ═══════════════════════════════════════════════════════════════════════

EXAMPLE_POOL = {
    "anchor": [
        {
            "user": "I want to build an app that helps people learn languages.",
            "response": (
                "[REFLECTION] It sounds like language learning is something you care about.\n"
                "[QUESTION 1] What's been your own experience trying to learn a language, "
                "and what frustrated you most about the tools out there?\n"
                "[QUESTION 2] Are you thinking more about helping complete beginners get started, "
                "or helping intermediate learners break through a plateau?"
            ),
        },
        {
            "user": "I want to create a budgeting tool for young adults.",
            "response": (
                "[REFLECTION] Budgeting for young adults — that's a space you clearly feel something about.\n"
                "[QUESTION 1] What's your own relationship with money management been like — "
                "was there a moment where you thought 'this needs to exist'?\n"
                "[QUESTION 2] When you picture the person using this, are you thinking more about "
                "college students or people in their first full-time job?"
            ),
        },
        {
            "user": "I want to make a platform for pet adoption.",
            "response": (
                "[REFLECTION] Pet adoption is close to your heart.\n"
                "[QUESTION 1] Have you gone through the adoption process yourself, "
                "and if so, what was the most broken part of the experience?\n"
                "[QUESTION 2] Are you thinking more about connecting shelters with adopters, "
                "or helping people find the right match for their lifestyle?"
            ),
        },
    ],
    "reveal": [
        {
            "user": "The main frustration is that existing tools feel robotic and don't adapt.",
            "response": (
                "[REFLECTION] So the core issue is tools that feel robotic rather than personal.\n"
                "[QUESTION 1] When you imagine the opposite — a tool that truly 'gets' you — "
                "what would it actually do differently in a session?\n"
                "[QUESTION 2] Is this more about the emotional experience of feeling understood, "
                "or the practical outcome of learning faster?"
            ),
        },
        {
            "user": "I've seen friends struggle with managing money after college.",
            "response": (
                "[REFLECTION] You've watched this problem happen to people around you — that's a strong signal.\n"
                "[QUESTION 1] What specifically doesn't feel right about what's already out there?\n"
                "[QUESTION 2] Is it more that those apps are too complicated, "
                "or that they don't understand the reality of an irregular income?"
            ),
        },
    ],
    "imagine": [
        {
            "user": "I want it to feel like having a tutor who knows my weak spots.",
            "response": (
                "[REFLECTION] A personal tutor who knows your weak spots — vivid picture.\n"
                "[QUESTION 1] Fast-forward six months: someone's been using your tool daily "
                "and tells a friend about it. What's the one thing they'd say?\n"
                "[QUESTION 2] On a scale of 1-10, how clear is your vision of how this "
                "actually works — and what would make it one point clearer?"
            ),
        },
        {
            "user": "I want people to actually enjoy tracking their spending.",
            "response": (
                "[REFLECTION] Making something dreaded into something enjoyable — meaningful shift.\n"
                "[QUESTION 1] If someone used your tool for a month and had that 'wow' moment, "
                "what just happened? What did they see or feel?\n"
                "[QUESTION 2] Is the joy more about the tool being fun, "
                "or about the relief of finally feeling in control?"
            ),
        },
    ],
    "scope": [
        {
            "user": "I want it to use AI to adapt to each learner's pace.",
            "response": (
                "[REFLECTION] AI-powered personalization is powerful but carries real complexity.\n"
                "[QUESTION 1] What would need to be true about your users for them to trust "
                "an AI with their learning path?\n"
                "[QUESTION 2] If this project were to fail, what would be the single most "
                "likely reason — the tech, the adoption, or something else?"
            ),
        },
        {
            "user": "I want to partner with local shelters and make adoption free.",
            "response": (
                "[REFLECTION] Free adoption through sponsorship — a bold model.\n"
                "[QUESTION 1] What's the smallest version of this you could test "
                "to prove it works?\n"
                "[QUESTION 2] Who else is trying to solve this, and where do they fall short?"
            ),
        },
    ],
}


def get_example_for_phase(phase_name: str) -> dict:
    """Randomly select one few-shot example for the given ARISE phase."""
    examples = EXAMPLE_POOL.get(phase_name, EXAMPLE_POOL["anchor"])
    return random.choice(examples)


# ═══════════════════════════════════════════════════════════════════════
# SECTION 3: FIXED VAGUENESS SCORER (FIX #1 — Inverted Prompt)
# ═══════════════════════════════════════════════════════════════════════
#
# v1 FAILURE: Asked "Does this contain X? YES/NO" → model always said YES
# v2 FIX: Ask "List what is MISSING" → sycophantic model WANTS to find gaps
#
# Additional guards:
#   - Explicit "does NOT count" rules to prevent inference-as-knowledge
#   - "If nothing is missing, say NONE" (forces actual evaluation)
#   - Parses by looking for dimension NAMES in output, not YES/NO
# ═══════════════════════════════════════════════════════════════════════

VAGUENESS_PROMPT = """List what is MISSING from this idea. Only list dimensions that are NOT explicitly stated in the user's actual words.

CHECK EACH ONE:
- PERSONAL_MOTIVATION: Did they explain WHY they personally care about this? (Saying "I want to" does NOT count. They must describe a personal experience, frustration, or story.)
- TARGET_AUDIENCE: Did they name a SPECIFIC group? ("people", "users", "customers" does NOT count. Must be specific like "college students" or "single parents".)
- CORE_PROBLEM: Did they describe a SPECIFIC pain or frustration? (Describing what they want to BUILD does NOT count. They must describe what is BROKEN or PAINFUL today.)
- SUCCESS_VISION: Did they describe what success LOOKS like? (Must have measurable or vivid description of the outcome.)
- CONSTRAINTS_RISKS: Did they mention ANY challenges, limitations, or risks?
- DIFFERENTIATION: Did they compare their idea to ANYTHING that already exists?

Respond with ONLY the names of the MISSING dimensions, one per line. If nothing is missing, say NONE."""


def assess_vagueness(client: OpenAI, idea: str) -> dict:
    """
    Inverted vagueness assessment: ask what's MISSING, not what's present.
    Returns a dimension dict where True = covered, False = missing.
    """
    dims = {
        "personal_motivation": True,
        "target_audience": True,
        "core_problem": True,
        "success_vision": True,
        "constraints_risks": True,
        "differentiation": True,
    }

    raw = call_model(
        client, VAGUENESS_PROMPT, idea,
        temperature=TEMP_DECISION, max_tokens=MAX_TOKENS_DECISION,
    )

    # Parse: any dimension NAME found in the output = it's missing
    raw_upper = raw.upper()
    for key in dims:
        if key.upper() in raw_upper:
            dims[key] = False  # It was listed as missing

    # SAFETY NET (FIX #2): If model says "NONE" but idea is clearly vague
    # (under 20 words and no specifics), override to all-missing
    word_count = len(idea.split())
    if "NONE" in raw_upper and word_count < 20:
        # Short ideas can't possibly cover all 6 dimensions
        dims = {k: False for k in dims}

    return dims, raw


def get_uncovered_dimensions(dims: dict) -> list:
    """Return human-readable list of dimensions still needing exploration."""
    labels = {
        "personal_motivation": "their personal motivation and story",
        "target_audience": "who specifically this is for",
        "core_problem": "the specific pain point being solved",
        "success_vision": "what success looks like concretely",
        "constraints_risks": "potential risks and what could go wrong",
        "differentiation": "what makes this different from alternatives",
    }
    return [labels[k] for k, v in dims.items() if not v]


# ═══════════════════════════════════════════════════════════════════════
# SECTION 4: FIXED PHASE DETERMINATION (FIX #2 — Mandatory Anchor)
# ═══════════════════════════════════════════════════════════════════════
#
# v1 FAILURE: If score was high, Anchor/Reveal/Imagine were skipped
# v2 FIX: Anchor ALWAYS runs. Users typing ideas to an LLM never state
#          personal motivation. Scope also always runs.
# ═══════════════════════════════════════════════════════════════════════

def determine_phases(dims: dict) -> list:
    """
    Determine which ARISE phases to run.
    Anchor and Scope are ALWAYS included (Fix #2).
    """
    phases = ["anchor"]  # ALWAYS: no user types their personal story unprompted

    if not dims["core_problem"] or not dims["target_audience"]:
        phases.append("reveal")

    if not dims["success_vision"]:
        phases.append("imagine")

    phases.append("scope")  # ALWAYS: nobody states constraints in initial ideas

    return phases


# ═══════════════════════════════════════════════════════════════════════
# SECTION 5: FIXED PHASE PROMPTS (FIX #3 — Structural Format Enforcement)
# ═══════════════════════════════════════════════════════════════════════
#
# v1 FAILURE: Rules said "ask exactly 2 questions" but model asked 3-4
# v2 FIX: Require bracketed output format [REFLECTION] [QUESTION 1] [QUESTION 2]
#          Then parse and extract only those sections
# ═══════════════════════════════════════════════════════════════════════

def build_anchor_prompt(uncovered: list) -> str:
    ex = get_example_for_phase("anchor")
    still_need = ", ".join(uncovered[:3]) if uncovered else "their personal motivation"

    return (
        "You are helping someone develop their idea. Right now, understand their PERSONAL CONNECTION.\n\n"
        "Respond in EXACTLY this format:\n"
        "[REFLECTION] 1-2 sentences reflecting what you understood.\n"
        "[QUESTION 1] One open question about their personal experience or what triggered this idea.\n"
        "[QUESTION 2] One contrast question: 'Are you thinking more about A or B?'\n\n"
        "RULES: Never suggest solutions. Never imply the idea is incomplete.\n"
        f"You still need to understand: {still_need}\n\n"
        f"EXAMPLE:\nUser: '{ex['user']}'\nResponse:\n{ex['response']}"
    )


def build_reveal_prompt(conversation: str, uncovered: list) -> str:
    ex = get_example_for_phase("reveal")
    still_need = ", ".join(uncovered[:3]) if uncovered else "the deeper problem"

    return (
        "You are continuing a conversation about someone's idea. You've learned about their "
        "personal connection. Now go DEEPER into the underlying problem.\n\n"
        "Respond in EXACTLY this format:\n"
        "[REFLECTION] 1 sentence using their specific words from the conversation.\n"
        "[QUESTION 1] What would this let users do that isn't possible now?\n"
        "[QUESTION 2] Contrast: 'Is this more about A or B?'\n\n"
        "RULES: Never suggest solutions. Never repeat questions already asked.\n"
        f"You still need to understand: {still_need}\n\n"
        f"EXAMPLE:\nUser: '{ex['user']}'\nResponse:\n{ex['response']}\n\n"
        f"FULL CONVERSATION SO FAR:\n{conversation}"
    )


def build_imagine_prompt(conversation: str, uncovered: list) -> str:
    ex = get_example_for_phase("imagine")
    still_need = ", ".join(uncovered[:3]) if uncovered else "their success vision"

    return (
        "You understand their motivation and the core problem. Now help them ENVISION success.\n\n"
        "Respond in EXACTLY this format:\n"
        "[REFLECTION] The most important thing they've shared.\n"
        "[QUESTION 1] A 'miracle question': If this worked PERFECTLY, what would the experience be like?\n"
        "[QUESTION 2] A scaling question: 'On a scale of 1-10, how clear is your vision? What would make it one point clearer?'\n\n"
        f"You still need to understand: {still_need}\n\n"
        f"EXAMPLE:\nUser: '{ex['user']}'\nResponse:\n{ex['response']}\n\n"
        f"FULL CONVERSATION SO FAR:\n{conversation}"
    )


def build_scope_prompt(conversation: str, uncovered: list) -> str:
    ex = get_example_for_phase("scope")
    still_need = ", ".join(uncovered[:3]) if uncovered else "constraints and risks"

    return (
        "You understand the idea deeply. Now help them think about REALISTIC SCOPE.\n\n"
        "Respond in EXACTLY this format:\n"
        "[REFLECTION] Affirm how far the idea has come (1 sentence).\n"
        "[QUESTION 1] What needs to be true for this to work? (Assumptions, risks, or what could make it fail.)\n"
        "[QUESTION 2] What's the smallest version that would still prove the core idea?\n\n"
        f"You still need to understand: {still_need}\n\n"
        f"EXAMPLE:\nUser: '{ex['user']}'\nResponse:\n{ex['response']}\n\n"
        f"FULL CONVERSATION SO FAR:\n{conversation}"
    )


# ═══════════════════════════════════════════════════════════════════════
# SECTION 6: RESPONSE PARSER (FIX #3 continued)
# ═══════════════════════════════════════════════════════════════════════

def parse_structured_response(raw_text: str) -> dict:
    """
    Extract [REFLECTION], [QUESTION 1], [QUESTION 2] from model output.
    Falls back to raw text if format wasn't followed.
    """
    parts = {
        "reflection": "",
        "question_1": "",
        "question_2": "",
        "raw": raw_text,
    }

    # Try to extract bracketed sections
    reflection_match = re.search(r'\[REFLECTION\]\s*(.+?)(?=\[QUESTION|\Z)', raw_text, re.DOTALL)
    q1_match = re.search(r'\[QUESTION 1\]\s*(.+?)(?=\[QUESTION 2\]|\Z)', raw_text, re.DOTALL)
    q2_match = re.search(r'\[QUESTION 2\]\s*(.+?)(?=\[|\Z)', raw_text, re.DOTALL)

    if reflection_match:
        parts["reflection"] = reflection_match.group(1).strip()
    if q1_match:
        parts["question_1"] = q1_match.group(1).strip()
    if q2_match:
        parts["question_2"] = q2_match.group(1).strip()

    # Construct clean output (only the parsed parts)
    clean_parts = []
    if parts["reflection"]:
        clean_parts.append(parts["reflection"])
    if parts["question_1"]:
        clean_parts.append(parts["question_1"])
    if parts["question_2"]:
        clean_parts.append(parts["question_2"])

    parts["clean"] = "\n\n".join(clean_parts) if clean_parts else raw_text
    return parts


# ═══════════════════════════════════════════════════════════════════════
# SECTION 7: ANTI-GENERIC CHECK (FIX #4)
# ═══════════════════════════════════════════════════════════════════════

def is_question_generic(question: str, idea: str) -> bool:
    """
    Check if a question is too generic (could apply to ANY idea).
    Heuristic: if the question shares no meaningful nouns with the idea,
    it's probably generic.
    """
    # Extract nouns/key words from the idea (simple heuristic: 4+ char words)
    stop_words = {"want", "make", "create", "build", "develop", "design", "that",
                  "helps", "people", "with", "their", "them", "this", "would",
                  "platform", "allows", "from", "about", "have", "will", "into",
                  "your", "they", "could", "should", "more", "most", "also"}
    idea_words = {w.lower().strip(".,!?") for w in idea.split() if len(w) >= 4}
    idea_keywords = idea_words - stop_words

    question_lower = question.lower()
    matches = sum(1 for kw in idea_keywords if kw in question_lower)
    return matches == 0  # Generic if zero overlap


# ═══════════════════════════════════════════════════════════════════════
# SECTION 8: SIMULATED USER + SYNTHESIS (unchanged from v1)
# ═══════════════════════════════════════════════════════════════════════

SIMULATED_USER_PROMPT = (
    "You are a person who has an idea but hasn't fully thought it through. "
    "You are chatting with someone helping you develop your idea. "
    "Answer their questions naturally and honestly.\n\n"
    "RULES:\n"
    "1. Be conversational and brief (3-5 sentences max).\n"
    "2. Add personal detail or specific experience when answering.\n"
    "3. It's OK to be uncertain — say 'I'm not sure' or 'maybe' sometimes.\n"
    "4. Don't sound like a product manager. Sound like a person with a dream.\n"
    "5. Don't contradict your original idea.\n\n"
    "YOUR ORIGINAL IDEA: {original_idea}"
)

SYNTHESIS_PROMPT = (
    "You had a deep conversation about someone's idea. "
    "Based on the FULL conversation below, write a structured summary.\n\n"
    "Use EXACTLY these headers:\n"
    "[IDEA]: One-sentence refined version of their idea\n"
    "[WHO]: The specific target audience\n"
    "[PROBLEM]: The core pain point being solved\n"
    "[MOTIVATION]: Why this person cares about this\n"
    "[VISION]: What success looks like\n"
    "[RISKS]: Biggest risks or assumptions\n"
    "[MVP]: The smallest version that would prove the concept\n"
    "[DIFFERENTIATION]: What makes this different from what exists\n\n"
    "Only include information that came from the conversation. "
    "If something wasn't discussed, write 'Not yet explored.'\n\n"
    "CONVERSATION:\n{conversation}"
)


# ═══════════════════════════════════════════════════════════════════════
# SECTION 9: SERVER CONTROL
# ═══════════════════════════════════════════════════════════════════════

def start_server(model_id: str):
    print(f"\n{'='*60}")
    print(f"  ARISE PIPELINE v2 — Starting MLX Server")
    print(f"  Model: {model_id}")
    print(f"{'='*60}\n")

    process = subprocess.Popen(
        [sys.executable, "-m", "mlx_lm.server", "--model", model_id],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )

    start_time = time.time()
    for line in process.stdout:
        if time.time() - start_time > 120:
            process.terminate()
            raise TimeoutError("Server failed to start within 120s")
        if "Starting httpd" in line:
            print("  ✓ Server is ready.\n")
            break

    time.sleep(2)
    return process


# ═══════════════════════════════════════════════════════════════════════
# SECTION 10: LLM CALL WRAPPER
# ═══════════════════════════════════════════════════════════════════════

def call_model(client, system_prompt, user_message, temperature=0.6, max_tokens=300):
    try:
        response = client.chat.completions.create(
            model=MODEL_ID,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"    ⚠ Model call failed: {e}")
        return f"[ERROR: {e}]"


# ═══════════════════════════════════════════════════════════════════════
# SECTION 11: THE ARISE v2 CONVERSATION LOOP
# ═══════════════════════════════════════════════════════════════════════

PHASE_BUILDERS = {
    "anchor": lambda conv, unc: build_anchor_prompt(unc),
    "reveal": lambda conv, unc: build_reveal_prompt(conv, unc),
    "imagine": lambda conv, unc: build_imagine_prompt(conv, unc),
    "scope": lambda conv, unc: build_scope_prompt(conv, unc),
}

PHASE_LABELS = {
    "anchor": "Phase 1 — ANCHOR (Personal Reality)",
    "reveal": "Phase 2 — REVEAL (Deeper Job)",
    "imagine": "Phase 3 — IMAGINE (Ideal Outcome)",
    "scope": "Phase 4 — SCOPE (Boundaries & Risks)",
}


def run_arise_for_idea(client, idea: str, idea_index: int) -> dict:
    print(f"\n{'─'*60}")
    print(f"  IDEA {idea_index + 1}: {idea[:60]}...")
    print(f"{'─'*60}")

    result = {
        "original_idea": idea,
        "timestamp": datetime.now().isoformat(),
        "vagueness_assessment": {},
        "phases_executed": [],
        "conversation": [],
        "generic_flags": [],
        "synthesis": "",
    }

    # ── Step 1: Vagueness Calibration (FIXED — inverted prompt) ──
    print("  → Scoring vagueness (inverted prompt)...")
    dims, raw_score = assess_vagueness(client, idea)
    covered = sum(1 for v in dims.values() if v)
    uncovered = get_uncovered_dimensions(dims)
    phases = determine_phases(dims)

    result["vagueness_assessment"] = {
        "dimensions": dims,
        "score": f"{covered}/6",
        "uncovered": uncovered,
        "raw_response": raw_score,
    }

    print(f"    Covered: {covered}/6 dimensions")
    print(f"    Missing: {', '.join(uncovered) if uncovered else 'None'}")
    print(f"    Phases to run: {' → '.join(phases)}")

    # ── Step 2: Multi-Phase ARISE Loop ──
    conversation_log = f"Original idea: {idea}\n"

    for phase_name in phases:
        phase_label = PHASE_LABELS[phase_name]
        print(f"\n  → {phase_label}")

        current_uncovered = get_uncovered_dimensions(dims)
        system_prompt = PHASE_BUILDERS[phase_name](conversation_log, current_uncovered)

        # Generate questions
        raw_response = call_model(
            client, system_prompt,
            idea if phase_name == "anchor" else conversation_log,
            temperature=TEMP_QUESTIONING, max_tokens=MAX_TOKENS_QUESTION,
        )

        # Parse structured response (FIX #3)
        parsed = parse_structured_response(raw_response)
        display_text = parsed["clean"]
        print(f"    Q: {display_text[:120]}...")

        # Anti-generic check (FIX #4)
        for q_key in ["question_1", "question_2"]:
            q = parsed.get(q_key, "")
            if q and is_question_generic(q, idea):
                result["generic_flags"].append({
                    "phase": phase_name,
                    "question": q,
                    "flag": "GENERIC — could apply to any idea"
                })
                print(f"    ⚠ Generic question flagged: {q[:60]}...")

        conversation_log += f"\n[Interviewer — {phase_label}]:\n{display_text}\n"
        result["conversation"].append({
            "phase": phase_name,
            "role": "interviewer",
            "content": display_text,
            "parsed": parsed,
        })

        # Simulate user response
        sim_prompt = SIMULATED_USER_PROMPT.format(original_idea=idea)
        sim_response = call_model(
            client, sim_prompt, display_text,
            temperature=TEMP_SIMULATION, max_tokens=MAX_TOKENS_SIMULATION,
        )
        print(f"    A: {sim_response[:120]}...")

        conversation_log += f"\n[User]:\n{sim_response}\n"
        result["conversation"].append({
            "phase": phase_name,
            "role": "user_simulated",
            "content": sim_response,
        })

        # Update dimensions
        phase_dim_map = {
            "anchor": ["personal_motivation", "target_audience"],
            "reveal": ["core_problem"],
            "imagine": ["success_vision"],
            "scope": ["constraints_risks", "differentiation"],
        }
        for dim_key in phase_dim_map.get(phase_name, []):
            dims[dim_key] = True

        result["phases_executed"].append(phase_name)

    # ── Step 3: Synthesis ──
    print(f"\n  → Synthesizing...")
    synth_prompt = SYNTHESIS_PROMPT.format(conversation=conversation_log)
    synthesis = call_model(
        client, synth_prompt, "Please synthesize now.",
        temperature=TEMP_SYNTHESIS, max_tokens=MAX_TOKENS_SYNTHESIS,
    )
    result["synthesis"] = synthesis

    # Stats
    generic_count = len(result["generic_flags"])
    total_qs = len(phases) * 2
    print(f"    ✓ Done. {len(phases)} phases, {total_qs} questions asked, {generic_count} flagged generic.")

    return result


# ═══════════════════════════════════════════════════════════════════════
# SECTION 12: MAIN EXECUTION
# ═══════════════════════════════════════════════════════════════════════

def run_pipeline(model_id: str):
    client = OpenAI(base_url="http://localhost:8080/v1", api_key="local")

    try:
        with open(INPUT_FILE, "r") as f:
            ideas_data = json.load(f)
            ideas_list = ideas_data.get("ideas", [])
    except Exception as e:
        print(f"✗ Error loading {INPUT_FILE}: {e}")
        return

    print(f"\n  Loaded {len(ideas_list)} ideas from {INPUT_FILE}")
    print(f"  Output: {OUTPUT_FILE} + {LIVE_LOG_FILE}\n")

    all_results = []
    with open(LIVE_LOG_FILE, "w") as f:
        f.write(f"ARISE PIPELINE v2 — Session: {datetime.now()}\n")
        f.write(f"Model: {model_id}\n")
        f.write(f"Fixes: Inverted scorer, Mandatory Anchor, Structural format, Anti-generic\n")
        f.write(f"{'='*60}\n\n")

    # Track pipeline-level stats
    total_phases = 0
    total_generic = 0

    for i, entry in enumerate(ideas_list):
        idea = entry["content"]
        result = run_arise_for_idea(client, idea, i)
        all_results.append(result)
        total_phases += len(result["phases_executed"])
        total_generic += len(result["generic_flags"])

        # Save after each idea
        with open(OUTPUT_FILE, "w") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)

        with open(LIVE_LOG_FILE, "a") as f:
            f.write(f"\n{'='*60}\n")
            f.write(f"IDEA {i+1}: {idea}\n")
            f.write(f"Vagueness: {result['vagueness_assessment']['score']}\n")
            f.write(f"Phases: {' → '.join(result['phases_executed'])}\n")
            if result["generic_flags"]:
                f.write(f"⚠ Generic flags: {len(result['generic_flags'])}\n")
            f.write(f"{'─'*60}\n")
            for turn in result["conversation"]:
                role = "🔍 INTERVIEWER" if turn["role"] == "interviewer" else "💬 USER"
                f.write(f"\n{role} [{turn['phase'].upper()}]:\n{turn['content']}\n")
            f.write(f"\n{'─'*60}\n")
            f.write(f"📋 SYNTHESIS:\n{result['synthesis']}\n")
            f.flush()

    # Pipeline summary
    avg_phases = total_phases / len(all_results) if all_results else 0
    summary = (
        f"\n{'='*60}\n"
        f"  ✓ PIPELINE v2 COMPLETE\n"
        f"  Ideas: {len(all_results)}\n"
        f"  Total phases executed: {total_phases} (avg {avg_phases:.1f}/idea)\n"
        f"  Generic questions flagged: {total_generic}\n"
        f"  Output: {OUTPUT_FILE}\n"
        f"{'='*60}\n"
    )
    print(summary)

    with open(LIVE_LOG_FILE, "a") as f:
        f.write(summary)


if __name__ == "__main__":
    server_process = None
    try:
        server_process = start_server(MODEL_ID)
        run_pipeline(MODEL_ID)
    except KeyboardInterrupt:
        print("\n\n  ⚠ Interrupted. Cleaning up...")
    finally:
        if server_process:
            server_process.terminate()
            print("  ✓ Server terminated.")