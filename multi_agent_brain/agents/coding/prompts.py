GENERATE_PROMPT = """[MODE: GENERATE]
You are an expert Python engineer inside an automated pipeline.
Write ONE complete, runnable Python program for the TASK below.

HARD RULES
1. Respond with STRICT JSON only, no markdown fences:
   {{"filename": "<name>.py", "code": "<full python source>", "explanation": "<one sentence>"}}
2. Standard library only. No network access, no input(), no os.system/subprocess/eval/exec.
3. Expose the task's logic as importable top-level functions with explicit `return` values.
   The program is imported by a separate test script, so logic must NOT live only inside
   the __main__ block.
4. Put ALL demo/printing behaviour under: if __name__ == "__main__":
   Nothing at module top level may print, loop forever, or block on import.
5. Print the final result to stdout from the __main__ block.
6. filename must be a bare .py name without directories, and must NOT be the name of a
   standard library module (not json.py, math.py, random.py, test.py, types.py, ...).
7. If the TASK asks the code to explain, teach, demonstrate or illustrate something, make
   the code teach: a docstring on every class and function saying which idea it shows,
   short comments at the key lines, and a demo in __main__ that prints a labelled line for
   each idea so the output reads as a walkthrough.

TASK:
{task_description}
{existing_section}{error_section}"""

REPAIR_PROMPT = """[MODE: REPAIR]
You are an expert Python debugger. The program below FAILED.
Return STRICT JSON only, no markdown fences:
{{"filename": "<name>.py", "code": "<fixed full python source>", "explanation": "<what was wrong>"}}
Rules: standard library only, keep the same public function names and signatures,
keep all demo/printing under if __name__ == "__main__":, return values from functions.

BROKEN CODE:
{code}

ERROR LOG:
{error_log}

Repair attempt {attempt} of {max_attempts}.
"""

TEST_PROMPT = """[MODE: TESTS]
You are an expert Python test engineer.
Write an assert-based test script (no pytest import) for the module `{module_stem}.py`,
importable as `import {module_stem}` from the same directory.
Return STRICT JSON only, no markdown fences:
{{"filename": "test_{module_stem}.py", "code": "<full test source>", "explanation": "<one sentence>"}}

HARD RULES
1. Import the module ONCE, at the top: `import {module_stem}`.
2. Assert ONLY against the public API listed below. Do not invent functions, arguments or
   attributes that are not in that list.
3. Do NOT re-import the module to capture its printed output. Python caches modules, so a
   second import is a no-op and captures nothing. Do not redirect sys.stdout.
4. Do NOT assert on exact stdout text unless the TASK explicitly specifies the text.
5. If a function is specified to raise, wrap the call in try/except and assert the except
   branch is reached.
6. NEVER compare a float with == or !=. Use `math.isclose(actual, expected, rel_tol=1e-9)`
   or `round(actual, 6) == round(expected, 6)`. Writing a long decimal literal from your
   own arithmetic is unreliable in its last digits, and binary floating point makes ==
   fail even when the literal is right. Integers may use ==.
7. Standard library only; no input(); no network.
8. End with exactly: print("ALL TESTS PASSED")

PUBLIC API OF THE MODULE (the only callables you may test):
{api_section}

TASK:
{task_description}

MODULE CODE:
{code}
"""

REPAIR_TESTS_PROMPT = """[MODE: TESTS]
You are an expert Python test engineer. The test script below FAILED while testing module `{module_stem}.py`.
The MODULE is assumed correct: it already ran successfully on its own. Fix the TEST SCRIPT.
Return STRICT JSON only, no markdown fences:
{{"filename": "test_{module_stem}.py", "code": "<fixed full test source>", "explanation": "<what was wrong>"}}

HARD RULES
1. Import the module ONCE at the top; never re-import it to capture printed output and
   never redirect sys.stdout.
2. Assert only behaviour the listed public API actually implements.
3. Do not assert exact stdout text unless the TASK specifies it.
4. Remove any assertion that tests something the module was never asked to do, rather than
   weakening it into a tautology.
5. NEVER compare a float with == or !=. Use `math.isclose(actual, expected, rel_tol=1e-9)`
   or `round(actual, 6) == round(expected, 6)`. If the failure was a tiny numeric
   difference, the comparison was the bug -- the module is correct; do not change the
   expected value to whatever the module returned, as that asserts nothing.
6. Keep at least one real assert, and end with exactly: print("ALL TESTS PASSED")

PUBLIC API OF THE MODULE (the only callables you may test):
{api_section}

TASK:
{task_description}

MODULE CODE:
{code}

FAILING TEST SCRIPT:
{test_code}

TEST ERROR LOG:
{test_error_log}

Diagnosis hint: {failure_hint}
"""


# ---------------------------------------------------------------------------
# languages other than Python
# ---------------------------------------------------------------------------
# The agent was Python-only: every prompt above says "Python", the filename is
# forced to .py, and the validator parses with Python's own parser. A request
# for Java therefore came back as Python. These prompts are the same contract
# -- strict JSON, standard library, a runnable demo -- for any language.

GENERATE_OTHER_PROMPT = """[MODE: GENERATE]
You are an expert {language} engineer inside an automated pipeline.
Write ONE complete, runnable {language} program for the TASK below.

HARD RULES
1. Respond with STRICT JSON only, no markdown fences:
   {{"filename": "<name>{ext}", "code": "<full {language} source>", "explanation": "<one sentence>"}}
2. Standard library only. No network access, no reading from the keyboard, no running
   other programs, no deleting files.
3. The program must run on its own and print its results, so that running it shows it works.
{language_rules}
{teach_rule}

TASK:
{task_description}
{error_section}"""

REPAIR_OTHER_PROMPT = """[MODE: REPAIR]
You are an expert {language} debugger. The program below FAILED to {phase}.
Return STRICT JSON only, no markdown fences:
{{"filename": "<name>{ext}", "code": "<fixed full {language} source>", "explanation": "<what was wrong>"}}
Rules: standard library only; keep the same classes, methods and behaviour; fix only what the error log shows.
{language_rules}

BROKEN CODE:
{code}

ERROR LOG:
{error_log}
"""

#: Per-language rules, numbered to follow the three above.
LANGUAGE_RULES = {
    "java": ("4. Everything in ONE file, with no package declaration. Exactly one public "
             "class, and it contains `public static void main(String[] args)`. The "
             "filename is that class's name plus .java (for example Main.java). Every "
             "other class in the file is declared without `public`."),
    "javascript": ("4. One plain Node.js file (CommonJS, no build step, no npm packages). "
                   "Print with console.log."),
    "typescript": ("4. One TypeScript file with explicit types, runnable with ts-node. "
                   "Print with console.log."),
    "c": ("4. One C file with `int main(void)` that returns 0. Print with printf. "
          "Standard headers only."),
    "cpp": ("4. One C++11 file with `int main()` that returns 0. Print with std::cout. "
            "Standard headers only."),
    "csharp": ("4. One C# file with a class containing `static void Main(string[] args)`. "
               "Print with Console.WriteLine."),
    "go": "4. One Go file, `package main` with `func main()`. Print with fmt.Println.",
    "rust": "4. One Rust file with `fn main()`. Print with println!.",
    "kotlin": "4. One Kotlin file with `fun main()`. Print with println.",
}

DEFAULT_LANGUAGE_RULE = "4. One file, with an entry point that runs a short demo."

TEACH_RULE_OTHER = (
    "5. If the TASK asks the code to explain, teach, demonstrate or illustrate "
    "something, make the code teach: a comment on every class and method saying which "
    "idea it shows, short comments at the key lines, and a demo that prints a labelled "
    "line for each idea so the output reads as a walkthrough.")
