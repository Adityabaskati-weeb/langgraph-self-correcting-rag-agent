# Sample Output

Prompt:

```bash
python rag_agent.py "generate a Stable Diffusion script that creates an old man portrait in 20 inference steps"
```

Expected terminal flow:

```text
Loading documentation from cache: .cache/diffusers_docs.json
Retrieved 5 of 42 chunks with semantic retrieval for a 12000 character prompt context
Using Gemini model: gemini-2.5-flash
Generating code solution
Checking generated code with mode: syntax
Code validation passed
Decision: Finish

--- FINAL RESULT ---
Description:
 ...

Code:
 ...

Explanation:
 ...

Saved code: generated_outputs/generated_solution_YYYYMMDD_HHMMSS.py
Saved metadata: generated_outputs/generated_solution_YYYYMMDD_HHMMSS.json
```

Actual output depends on the Gemini model, quota, and retrieved documentation chunks.
