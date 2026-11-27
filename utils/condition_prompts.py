"""Target-independent instructions for exploring synthesis conditions."""


def independent_condition_review_instructions():
    """Review conditions without treating an SFT proposal as a constraint."""
    return """

Independent condition review:
Your goal is a chemically defensible, practical protocol for the exact
reactant-to-product transformation, not a justification of the supplied Conditions.
The scaffold policy constrains reactant identities only. It does not constrain
reagents, catalysts, solvents, temperature, or time.

The supplied Conditions are an unvalidated local model proposal, not a user
requirement, an experimental observation, or trusted precedent. Assess their
chemical identities from SMILES, including connectivity and salt composition.
Choose conditions on their merits; neither preserving nor replacing the proposal
is a goal. Consider established alternative activation or reagent systems before
selecting the most credible complete recipe for these substrates.

The recipe must account for the exact product connectivity and oxidation state,
including any required bond formation, elimination, or redox change. Distinguish
a catalyst from a consumed reagent and a reaction medium from workup materials.
Prefer a coherent, practical combination over retaining an unsupported component.
Explain the selected conditions and their evidence basis concisely.

Retrieved records are evidence only to the extent that their transformations and
substrates are relevant. If the precedents are weak analogies, use applicable
general chemical knowledge with explicit uncertainty; an absent retrieved example
does not by itself exclude an established method. Do not invent citations, yields,
or experimental validation. Preserve the requested output schema and candidate
count. Put the selected complete protocol in reaction_conditions and procedure,
not merely a discussion of possible alternatives in the rationale.
"""


def condition_exploration_instructions(candidate_count=10, strategy="portfolio", solvent_variant_count=4):
    if not 1 <= candidate_count <= 20:
        raise ValueError("candidate_count must be between 1 and 20")
    if strategy not in {"portfolio", "compatibility", "solvent_coverage"}:
        raise ValueError("Unknown condition exploration strategy")
    if not 1 <= solvent_variant_count <= 20:
        raise ValueError("solvent_variant_count must be between 1 and 20")
    instructions = f"""

Condition exploration task:
Produce a shortlist of {candidate_count} distinct, chemically defensible
complete condition sets for the exact transformation. Preserve the reactants
according to the scaffold policy above. The supplied Conditions are an unvalidated
local model suggestion, not experimental evidence or user constraints. Reagents,
solvents, temperature, and time may all be revised independently. Evaluate the
suggestion fairly; neither retaining nor replacing it is a goal by itself.

Identify the chemical species from their SMILES, including salt connectivity,
before assessing their roles. Check the exact product oxidation state and any
required condensation, cyclization, dehydration, or redox steps. Distinguish a
catalyst from a terminal reagent and a reaction solvent from workup materials.
Each proposed condition set must account for these requirements as a whole.

Seek coverage of genuinely different workable conditions, not just temperature
or time variations. Consider both catalytic and stoichiometric implementations
when chemically justified, and consider multiple compatible solvent systems for
a credible reagent system. Sharing a reagent does not make two recipes duplicates
when their reaction solvents or redox support differ substantively. Do not assume
that a solvent's chemical role transfers to another solvent. Avoid speculative
combinations or padding the list with clearly inferior recipes merely for variety.

Rank by chemical plausibility and support for the exact transformation. Distinguish
direct retrieved precedent, analogy, and general chemical knowledge. Retrieved
examples with different transformations do not establish the proposed conditions.
Do not invent citations, measured yields, or experimental validation.

Return ONE JSON object. Keep the requested top-level recipe schema for the best
candidate. Add an alternative_recipes array containing {candidate_count - 1}
other complete recipes in ranked order. Each alternative must contain its own
reaction_name, recommendation_and_ranking, reactant_revision, reaction_conditions
(reactants, reagents, solvents, temperature, time), and procedure. Include explicit
SMILES and quantities for every component. The primary recipe is candidate 1;
alternatives are candidates 2 onward. Do not nest further alternatives or replace
complete alternative recipes with prose descriptions. Use concise procedures and
rationales. State the evidence basis and uncertainty for each candidate. Check the
candidate count before returning. If there are fewer defensible candidates, state
the shortfall explicitly rather than inventing a recipe to meet the count.
"""
    if strategy in {"compatibility", "solvent_coverage"}:
        instructions += """

For shortlist coverage, assess reagent-system choices and solvent-system choices
separately before selecting their compatible combinations. Do not collapse each
reagent system to its single most familiar solvent. Include credible alternative
media and the corresponding necessary changes in reagent loading or redox support.
Every returned combination must remain a coherent synthesis of the exact product.
"""
    if strategy == "solvent_coverage":
        variants = min(solvent_variant_count, candidate_count)
        instructions += f"""

Balance shortlist coverage between reagent systems and reaction media. Allocate
{variants} candidate slots to distinct, chemically defensible reaction-solvent
systems for the most promising reagent/activation family you identify, and use
the remaining slots for other reagent systems. Similar bulk solvent polarity
does not imply identical chemical roles. Reassess reagent loading and terminal
redox support independently for each medium; do not transfer a solvent-dependent
mechanism unchanged. Select the reagent family and all solvents yourself from
chemical plausibility and evidence. If fewer solvent variants are defensible,
use the remaining slots for other credible conditions and explain the shortfall.
Rank the final complete recipes by plausibility, not by this allocation order.
"""
    return instructions
