"""
This module contains the prompt templates and few-shot examples.
"""

demos = {"generation": '''Question: What is the national currency of the country where Bajan is spoken?
SPARQL: 
PREFIX ns: <http://rdf.freebase.com/ns/>
SELECT DISTINCT ?x
WHERE {{
FILTER (?x != ?c)
FILTER (!isLiteral(?x) OR lang(?x) = '' OR langMatches(lang(?x), 'en'))
?c ns:location.country.languages_spoken ns:m.03xx69 . 
?c ns:location.country.currency_used ?x .
}}
mention entity:
{{m.03xx69: Bajan Language}}
inference chain:
1. ?c ns:location.country.languages_spoken ns:m.03xx69 .
2. ?c ns:location.country.currency_used ?x .
pairs:
[
    ["Countries that speak Barbadian", "?c ns:location.country.languages_spoken ns:m.03xx69 ."],
    ["The country's currency", "?c ns:location.country.currency_used ?x ."]
]

''',
        "generation2":'''Question: Country that held a 3rd Australian Parliament session and also participated in the Vietnam war.?
SPARQL: 
PREFIX ns: <http://rdf.freebase.com/ns/>
SELECT DISTINCT ?x
WHERE {{
FILTER (?x != ns:m.07_nf)
FILTER (!isLiteral(?x) OR lang(?x) = '' OR langMatches(lang(?x), 'en'))
ns:m.07_nf ns:military.military_conflict.combatants ?y .
?y ns:military.military_combatant_group.combatants ?x .
?x ns:government.governmental_jurisdiction.governing_officials ?c .
?c ns:government.government_position_held.legislative_sessions ns:m.051qn0q . 
}}
mention entity:
{{'m.07_nf': 'Vietnam War', 'm.051qn0q': '3rd Australian Parliament'}}
inference chain:
1. ns:m.07_nf ns:military.military_conflict.combatants ?y . ?y ns:military.military_combatant_group.combatants ?x .
2. ?x ns:government.governmental_jurisdiction.governing_officials ?c .
3. ?c ns:government.government_position_held.legislative_sessions ns:m.051qn0q .

pairs:
[
    ["Countries involved in the Vietnam War", "ns:m.07_nf ns:military.military_conflict.combatants ?y . ?y ns:military.military_combatant_group.combatants ?x ."],
    ["Countries with governing officials who held office", "?x ns:government.governmental_jurisdiction.governing_officials ?c ."],
    ["Officials who participated in the 3rd Australian Parliament session", "?c ns:government.government_position_held.legislative_sessions ns:m.051qn0q ."]
]

''',
        "order": '''Question: Who were Queen Elizabeth the 1st's parents, and which one died first.?
SPARQL: 
PREFIX ns: <http://rdf.freebase.com/ns/>
SELECT DISTINCT ?x
WHERE {{
FILTER (?x != ns:m.02rg_)
FILTER (!isLiteral(?x) OR lang(?x) = '' OR langMatches(lang(?x), 'en'))
ns:m.02rg_ ns:people.person.parents ?x .
?x ns:people.deceased_person.date_of_death ?num .
}}
ORDER BY ?num LIMIT 1
mention entity:
{{'m.02rg_': 'Elizabeth I of England'}}
inference chain:
1. ns:m.02rg_ ns:people.person.parents ?x .
pairs:
[
    ["Queen Elizabeth the 1st's parents", "ns:m.02rg_ ns:people.person.parents ?x ."],
    ["Which parent died first", "?x ns:people.deceased_person.date_of_death ?num . ORDER BY ?num LIMIT 1"]
]

''',
        "integer": '''Question: Which shows produced by Henry Winkler have less than 138 episodes?
SPARQL: 
PREFIX ns: <http://rdf.freebase.com/ns/>
SELECT DISTINCT ?x
WHERE {{
FILTER (?x != ns:m.024jwt)
FILTER (!isLiteral(?x) OR lang(?x) = '' OR langMatches(lang(?x), 'en'))
ns:m.024jwt ns:tv.tv_producer.programs_produced ?y .
?y ns:tv.tv_producer_term.program ?x .
?x ns:tv.tv_program.number_of_episodes ?num .
FILTER (xsd:integer(?num) < 138) . 
}}
mention entity:
{{'m.024jwt': 'Henry Winkler'}}
inference chain:
1. ns:m.024jwt ns:tv.tv_producer.programs_produced ?y . ?y ns:tv.tv_producer_term.program ?x .

pairs:[
    ["Shows produced by Henry Winkler", "ns:m.024jwt ns:tv.tv_producer.programs_produced ?y . ?y ns:tv.tv_producer_term.program ?x ."],
    ["Shows with less than 138 episodes", "?x ns:tv.tv_program.number_of_episodes ?num . FILTER (xsd:integer(?num) < 138) ."]
]

'''}


phrase_level_segmentation_prompt = '''Given a question, SPARQL, mid and its entity name, and the main reasoning path, split the question and SPARQL into pairs of clauses based on the given reasoning path. The parts that do not belong to the reasoning path also need to be split.

For example:
{}Only output the results, no explain.

Question: {}
SPARQL: 
{}
mention entity:
{}
inference chain:
{}
pairs:'''

question_decomposition_prompt = """Decompose the given question into sub-question. There should be no nesting between sub-questions.
Question: {}
Sub-questions:
"""