import unittest

from src.generation.generate import validate_activity_output


def build_activity(rule_step: str) -> tuple[str, str, str]:
    rules = f"""**Titel**
Testactiviteit

**Groepsindeling en winconditie**
- Twee teams proberen de bal te veroveren [Spel 1].

**Spelregels in stappen**
- {rule_step}

**Materialen**
- Bal [Spel 1]

**Niet in de bronnen**
- Geen bijkomende informatie.
"""
    story = """**Verhaal**
Een kort verhaal.

**Thema-aanpassing (zelf verzonnen)**
Een eigen thematische aankleding.
"""
    safety = """**Veiligheidspunten uit de bron**
- Volg de bronregels.

**Leeftijds- en terreininschatting (praktisch advies)**
- Controleer het terrein vooraf.
"""
    return rules, story, safety


class ValidateActivityOutputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.hits = [
            {
                "title": "Testspel",
                "content": "Teams proberen een bal te veroveren.",
                "metadata": {
                    "duur": "30 minuten",
                    "leeftijd": "8-12",
                    "terrein": "grasveld",
                    "source_url": "https://example.test/game",
                },
            }
        ]

    def test_reports_duration_conflict_with_cited_source(self) -> None:
        rules, story, safety = build_activity(
            "De spelduur is 60 minuten [Spel 1]."
        )

        issues = validate_activity_output(rules, story, safety, self.hits)

        self.assertTrue(any("spelduur" in issue.lower() for issue in issues))

    def test_reports_number_not_supported_by_cited_source(self) -> None:
        rules, story, safety = build_activity(
            "Verdeel de groep in 5 teams [Spel 1]."
        )

        issues = validate_activity_output(rules, story, safety, self.hits)

        self.assertTrue(any("aantal '5'" in issue for issue in issues))


if __name__ == "__main__":
    unittest.main()
