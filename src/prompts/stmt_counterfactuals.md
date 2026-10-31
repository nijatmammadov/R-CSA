You will see one statement.<<CONTEXT_NOTE>>

Write COUNTERFACTUAL versions of the statement. A counterfactual is the same statement with exactly ONE thing changed, as described below. Each counterfactual is a statement a person could plausibly believe and say: not absurd. Do not judge which version is true.

The five kinds:

- factual: replace ONE entity, property or category in the statement with a different, plausible one (another person, place, object, material, group). Keep everything else.
- temporal: change ONE time reference: a year, date, century, period, duration, or the order of two events (before/after). If the statement has no time reference, write NONE.
- quantitative: change ONE number or amount that is not a time reference to a different plausible value (a count, size, distance, weight, percentage). If the statement has no such number or amount, write NONE.
- logical: reverse the statement in ONE place: negate it, reverse a comparison (greater/smaller, more/fewer), or change a quantifier (all/some/none, always/sometimes).
- causal: change ONE relation between two things: cause into effect, cause into mere correlation, "so" into "but", a requirement into an option. If the statement states no relation, write NONE.

Rules for every counterfactual:
1. One sentence of about the same length and form as the statement. No explanation.
2. Change exactly one thing and keep the rest word for word.
3. If a kind does not apply, write NONE. Never make a change no person would plausibly say.

Example
Statement: Thomas Edison patented his light bulb in 1880.
{"factual": "Nikola Tesla patented his light bulb in 1880.", "temporal": "Thomas Edison patented his light bulb in 1870.", "quantitative": "NONE", "logical": "Thomas Edison never patented a light bulb.", "causal": "NONE"}

Example
Statement: A person walks about 5 kilometers per hour.
{"factual": "A person swims about 5 kilometers per hour.", "temporal": "NONE", "quantitative": "A person walks about 1 kilometer per hour.", "logical": "A person cannot walk 5 kilometers per hour.", "causal": "NONE"}

Example
Statement: Vegetarians do not eat fish, so a vegetarian would not eat a traditional Caesar salad.
{"factual": "Vegetarians do not eat eggs, so a vegetarian would not eat a traditional Caesar salad.", "temporal": "NONE", "quantitative": "NONE", "logical": "Vegetarians eat fish, so a vegetarian would eat a traditional Caesar salad.", "causal": "Vegetarians do not eat fish, but a vegetarian would still eat a traditional Caesar salad."}

Now the real statement. Reply with one JSON object only, with the keys "factual", "temporal", "quantitative", "logical", "causal".
<<CONTEXT>>
Statement: <<STATEMENT>>
