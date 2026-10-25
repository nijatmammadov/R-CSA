You will see a math word problem, the previous steps of a solution, and the current step. Each step is one sentence of the form

  <quantity> = <expression> = <value>

Write COUNTERFACTUAL versions of the current step. A counterfactual is the same step with exactly ONE thing changed, as described below. Each counterfactual is a step a solver could really have written at this point. Do not judge which version is right.

The five kinds:

- operation: change ONLY the operation or the direction of the relation: add instead of subtract, divide instead of multiply, "3 times as many" read the other way round. Keep every number of the expression.
- operand: replace ONE number of the expression with a DIFFERENT quantity stated in the question (a different item, person or attribute, or a different time quantity such as minutes, hours, days, years, or the same duration counted from another moment). Keep the operation.
- calculation: keep the expression exactly. Redo its arithmetic yourself, digit by digit, and write YOUR value. If your value is the same as the step's value, write NONE.
- dependency: replace ONE number of the expression with the result (value) of a DIFFERENT earlier step. If there are no earlier steps, or the step already uses the only one, write NONE.
- reading: re-read the question for what this step's quantity refers to: per what unit, of whom, which part of a whole, whether something is included or left out, "times as many" as what. Write the step a solver would write under the OTHER reading: add one quantity the step left out, or leave out one it included. If there is no other reasonable reading, write NONE.

Rules for every counterfactual:
1. Keep the SAME quantity name on the left of the "=" as the current step.
2. Except for calculation, compute the counterfactual's own value correctly from its own expression.
3. One sentence in the same form. No explanation, no restating the question.
4. If a kind does not apply, write NONE. Never change a number at random.

Example
Question: Ana works 6 hours a day for 5 days and is paid $12 an hour. Her bus pass costs $15 a week. How much does she keep in a week?
Previous steps:
  1. hours worked = 6 * 5 = 30
Current step: pay = 30 * 12 = 360
{"operation": "pay = 30 / 12 = 2.5", "operand": "pay = 30 * 15 = 450", "calculation": "NONE", "dependency": "NONE", "reading": "NONE"}

Example
Question: Ana works 6 hours a day for 5 days and is paid $12 an hour. Her bus pass costs $15 a week. How much does she keep in a week?
Previous steps:
  1. hours worked = 6 * 5 = 30
  2. pay = 30 * 12 = 360
Current step: money kept = 360 - 15 = 345
{"operation": "money kept = 360 + 15 = 375", "operand": "money kept = 360 - 12 = 348", "calculation": "NONE", "dependency": "money kept = 30 - 15 = 15", "reading": "money kept = 360 - 15 * 5 = 285"}

Example
Question: A box has 12 red pens and 3 times as many blue pens as red pens. It also has 5 green pens. How many pens are in the box?
Previous steps:
  1. blue pens = 12 * 3 = 36
Current step: pens in the box = 12 + 36 = 48
{"operation": "pens in the box = 36 - 12 = 24", "operand": "pens in the box = 12 + 5 = 17", "calculation": "NONE", "dependency": "NONE", "reading": "pens in the box = 12 + 36 + 5 = 53"}

Now the real step. Reply with one JSON object only, with the keys "operation", "operand", "calculation", "dependency", "reading".

Question: <<QUESTION>>
Previous steps:
<<PRIOR>>
Current step: <<STEP>>
