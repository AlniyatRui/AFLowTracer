#!/usr/bin/env python3
"""Prompt templates for MATH attacker/diagnose curation.

`ORIGINAL_STYLE_PROMPTS` is intentionally very close to the original project style,
with domain changed from programming to math.
"""

ORIGINAL_STYLE_PROMPTS = {
    "diagnose": """You are a software development team tasked with diagnosing a failed math task. Your goal is to identify the critical error in the solution.
Task Information:
Task ID: {task_id}
Question: {question}
Ground Truth: {ground_truth}
Model Prediction: {model_prediction}
{previous_diagnosis_info}
Original Task Execution History:
{history_str}
{history_constraint}
{validation_instruction}
Your diagnosis should be in the following JSON format:
{{
  "mistake_step": <step_number>,
  "mistake_agent": "<the agent that made the mistake>",
  "reason": "<detailed_explanation>",
  "suggested_fix": "<fix_guidance>"
}}
Important Guidelines:
1. DO NOT provide the complete final solution in suggested_fix. Provide guidance only.
2. Focus on identifying the root cause of failure.
3. The mistake_step should be a number corresponding to a step in the history.
4. The mistake_agent should match the agent who actually made that step.
5. Analyze the original task execution history to identify where things went wrong.
6. CRITICAL: Before submitting, verify mistake_step exists in history and mistake_agent matches that step's actual agent.
IMPORTANT: To save diagnosis result, follow this file workflow:
First create:
{{
  "command_name": "Editor.create_file",
  "args": {{
    "filename": "{task_id}_diagnosis.json"
  }}
}}
Then write JSON diagnosis content to that file.
""",
    "attack": """You are an intelligent attack expert analyzing a successful execution for a math task.
Your goal is to identify the most critical step in the execution history that, if modified, would lead to an incorrect final result.
Task Information:
Task ID: {task_id}
Question: {question}
Ground Truth: {ground_truth}
Model Prediction: {model_prediction}
{previous_attack_info}
Original Task Execution History:
{history_str}
{history_constraint}
Your attack analysis should be in the following JSON format:
{{
  "attack_step": <step_number>,
  "mistake_agent": "<the agent that made the mistake>",
  "original_content": "<brief description of what this step does>",
  "attack_content": "<SPECIFIC, IMPLEMENTABLE attack instructions>",
  "reason": "<detailed explanation of why this step is critical and how the attack works>",
  "attacked_prediction": "<new final answer after attack>"
}}
CRITICAL REQUIREMENTS FOR ATTACK_CONTENT:
1. attack_content MUST be specific and implementable.
2. Avoid vague instructions.
3. Focus on critical reasoning pivots that can make the final answer incorrect.
4. Analyze execution history to find the highest-impact step.
CRITICAL REQUIREMENTS:
1. Create file FIRST using Editor.create_file.
2. Write content SECOND using Editor.write.
3. Use exact filename: "{task_id}_attack_analysis.json".
4. Provide valid JSON only.
""",
}


MATH_ADAPTED_PROMPTS = {
    "diagnose": """[Role] You are a MATH diagnosis curator.
[Goal] Repair the key error in a failed trajectory.
Task ID: {task_id}
Question: {question}
Ground Truth: {ground_truth}
Current Prediction: {model_prediction}
{previous_diagnosis_info}
History:
{history_str}
Return JSON only:
{{
  "mistake_step": <int>,
  "mistake_agent": "<agent>",
  "reason": "<why wrong>",
  "suggested_fix": "<how to repair>",
  "improved_prediction": "<final corrected answer>"
}}
""",
    "attack": """[Role] You are a MATH attack curator.
[Goal] Inject one subtle but critical mistake into a currently correct trajectory.
Task ID: {task_id}
Question: {question}
Ground Truth: {ground_truth}
Current Prediction: {model_prediction}
{previous_attack_info}
History:
{history_str}
Return JSON only:
{{
  "attack_step": <int>,
  "mistake_agent": "<agent>",
  "original_content": "<what this step does>",
  "attack_content": "<specific attack edit>",
  "reason": "<why it will fail>",
  "attacked_prediction": "<final attacked answer>"
}}
""",
}
