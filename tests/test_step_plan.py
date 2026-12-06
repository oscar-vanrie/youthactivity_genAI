import base64
import unittest
from io import BytesIO
from unittest.mock import Mock, patch

from PIL import Image

from src.generation.visuals import (
    _google_image,
    _pollinations,
    _try_generate_image,
    generate_cloudflare_flux_image,
    is_cloudflare_flux_configured,
)
from src.generation.step_plan import (
    StepScene,
    StepCard,
    concise_step_description,
    extract_step_cards,
    generate_step_scenes,
    prepare_numbered_step_images,
    render_step_plan_pdf,
    render_step_plan_png,
    render_step_plan_svg,
    render_step_scene_svg,
    render_simple_step_illustration,
)


class StepPlanTests(unittest.TestCase):
    def test_extracts_steps_and_continuations_until_next_heading(self) -> None:
        output = """**Spelregels in stappen**
1. **Verdeel de groep** in twee teams [Spel 1].
   Geef elk team een lint.
2) Verzamel de voorwerpen.

**Materialen**
- Linten [Spel 1]
"""

        steps = extract_step_cards(output)

        self.assertEqual(
            [step.text for step in steps],
            [
                "Verdeel de groep in twee teams [Spel 1]. Geef elk team een lint.",
                "Verzamel de voorwerpen.",
            ],
        )

    def test_returns_no_cards_without_a_step_list(self) -> None:
        output = "**Spelregels in stappen**\nGeen stappen beschikbaar.\n\n**Materialen**"

        self.assertEqual(extract_step_cards(output), [])

    def test_shortens_step_description_and_removes_citation(self) -> None:
        self.assertEqual(
            concise_step_description(
                "**Verdeel de groep** in twee teams [Spel 1]. Geef elk team een lint."
            ),
            "Verdeel de groep in twee teams.",
        )
        self.assertLessEqual(
            len(concise_step_description("Verzamel alle voorwerpen en breng ze daarna terug.", 25)),
            25,
        )

    def test_llm_creates_distinct_structured_scenes_for_each_step(self) -> None:
        response = """[
          {"action":"searching","object":"map","setting":"forest","participants":2},
          {"action":"carrying","object":"flag","setting":"field","participants":1}
        ]"""
        with patch(
            "src.generation.step_plan.get_llm",
            return_value=object(),
        ), patch(
            "src.generation.step_plan.invoke_llm",
            return_value=response,
        ) as invoke:
            scenes, fallback_steps = generate_step_scenes(
                "Spionnen",
                "Geheime missie",
                ["Zoek de kaart.", "Draag de vlag naar het veld."],
            )

        self.assertEqual(
            scenes,
            [
                StepScene("searching", "map", "forest", 2),
                StepScene("carrying", "flag", "field", 1),
            ],
        )
        self.assertEqual(fallback_steps, [])
        self.assertIn("Zoek de kaart", invoke.call_args.args[1])

    def test_google_image_decodes_returned_image(self) -> None:
        image_bytes = b"test-image"
        response = Mock()
        response.ok = True
        response.json.return_value = {
            "output_image": {
                "data": base64.b64encode(image_bytes).decode("ascii"),
                "mime_type": "image/png",
            }
        }

        with patch(
            "src.generation.visuals._get_google_api_key",
            return_value="test-key",
        ), patch("src.generation.visuals.requests.post", return_value=response):
            generated = _google_image("draw a clear action")

        self.assertEqual(generated, image_bytes)

    def test_cloudflare_flux_decodes_returned_image(self) -> None:
        image_bytes = b"flux-image"
        response = Mock()
        response.ok = True
        response.json.return_value = {
            "success": True,
            "result": {"image": base64.b64encode(image_bytes).decode("ascii")},
        }

        with patch.dict(
            "os.environ",
            {
                "CLOUDFLARE_ACCOUNT_ID": "test-account",
                "CLOUDFLARE_API_TOKEN": "test-token",
            },
        ), patch(
            "src.generation.visuals.requests.post", return_value=response
        ) as post:
            generated = generate_cloudflare_flux_image("draw a clear action")

        self.assertEqual(generated, image_bytes)
        self.assertIn(
            "/accounts/test-account/ai/run/@cf/black-forest-labs/flux-1-schnell",
            post.call_args.args[0],
        )
        self.assertEqual(
            post.call_args.kwargs["headers"]["Authorization"], "Bearer test-token"
        )
        self.assertEqual(post.call_args.kwargs["json"]["steps"], 4)

    def test_cloudflare_flux_is_used_for_theme_visual_when_configured(self) -> None:
        image_bytes = b"theme-image"
        with patch(
            "src.generation.visuals.is_cloudflare_flux_configured",
            return_value=True,
        ), patch(
            "src.generation.visuals.generate_cloudflare_flux_image",
            return_value=image_bytes,
        ) as generate_image, patch(
            "src.generation.visuals._get_google_api_key",
            return_value=None,
        ), patch(
            "src.generation.visuals._get_hf_token",
            return_value=None,
        ):
            generated, error = _try_generate_image("a colorful theme badge")

        self.assertEqual(generated, image_bytes)
        self.assertIsNone(error)
        generate_image.assert_called_once_with("a colorful theme badge")

    def test_cloudflare_flux_requires_both_credentials(self) -> None:
        with patch.dict(
            "os.environ",
            {"CLOUDFLARE_ACCOUNT_ID": "test-account"},
            clear=True,
        ):
            self.assertFalse(is_cloudflare_flux_configured())

        with patch.dict(
            "os.environ",
            {"CLOUDFLARE_API_TOKEN": "test-token"},
            clear=True,
        ):
            self.assertFalse(is_cloudflare_flux_configured())

    def test_flux_step_images_include_activity_context_and_step_numbers(self) -> None:
        scenes = [StepScene("searching", "map", "forest", 2)]
        image_bytes = render_simple_step_illustration("zoek kaart", "forest")
        with patch(
            "src.generation.step_plan.is_cloudflare_flux_configured",
            return_value=True,
        ), patch(
            "src.generation.step_plan.generate_cloudflare_flux_image",
            return_value=image_bytes,
        ) as generate_image:
            numbered = prepare_numbered_step_images(scenes)

        self.assertEqual([number for number, _ in numbered], [1])
        prompt = generate_image.call_args.args[0]
        self.assertIn("no visible text of any kind", prompt)
        self.assertIn("Action: searching. Object: map. Setting: forest.", prompt)
        self.assertIn("never copy these words into the image", prompt)
        self.assertIn("FINAL CHECK", prompt)
        self.assertNotIn("Geheime kaart", prompt)
        self.assertNotIn("Zoek de kaart in het bos", prompt)
        with Image.open(BytesIO(numbered[0][1])) as image:
            self.assertEqual(image.size, (560, 560))

    def test_invalid_scene_response_uses_step_specific_inference(self) -> None:
        with patch(
            "src.generation.step_plan.get_llm",
            return_value=object(),
        ), patch(
            "src.generation.step_plan.invoke_llm",
            return_value="not json",
        ):
            scenes, fallback_steps = generate_step_scenes(
                "Bosspel",
                "Bosmissie",
                ["Zoek de kaart in het bos.", "Ren naar de vlag."],
            )

        self.assertEqual([scene.action for scene in scenes], ["searching", "running"])
        self.assertEqual(fallback_steps, [1, 2])

    def test_svg_scenes_show_different_objects_and_actions(self) -> None:
        search_svg = render_step_scene_svg(
            StepScene("searching", "map", "forest", 2), 1
        )
        carry_svg = render_step_scene_svg(
            StepScene("carrying", "flag", "field", 1), 2
        )
        responsive_svg = render_step_scene_svg(
            StepScene("searching", "map", "forest", 2), 1, responsive=True
        )

        self.assertIn(">1</text>", search_svg)
        self.assertIn(">2</text>", carry_svg)
        self.assertNotEqual(search_svg, carry_svg)
        self.assertIn("#397A4A", search_svg)
        self.assertIn('width="100%"', responsive_svg)

    def test_pollinations_retries_after_rate_limit(self) -> None:
        limited = Mock()
        limited.ok = False
        limited.status_code = 402
        limited.json.return_value = {
            "error": {"message": "Free limit reached. Retry after 2s."}
        }
        image_response = Mock()
        image_response.ok = True
        image_response.headers = {"content-type": "image/png"}
        image_response.content = b"image"

        with patch(
            "src.generation.visuals.requests.get",
            side_effect=[limited, image_response],
        ), patch("src.generation.visuals.time.sleep") as sleep:
            image = _pollinations("a simple illustration")

        self.assertEqual(image, b"image")
        sleep.assert_called_once_with(3)

    def test_scenes_generate_numbered_raster_images_for_downloads(self) -> None:
        scenes = [
            StepScene("running", "flag", "field", 2),
            StepScene("searching", "map", "forest", 2),
        ]
        with patch(
            "src.generation.step_plan.is_cloudflare_flux_configured",
            return_value=False,
        ):
            numbered = prepare_numbered_step_images(scenes)

        self.assertEqual([number for number, _ in numbered], [1, 2])
        with Image.open(BytesIO(numbered[0][1])) as image:
            self.assertEqual(image.size, (560, 560))

    def test_renders_png_and_pdf_downloads(self) -> None:
        scenes = [
            StepScene("searching", "map", "forest", 2),
            StepScene("carrying", "flag", "field", 1),
        ]
        with patch(
            "src.generation.step_plan.is_cloudflare_flux_configured",
            return_value=False,
        ):
            images = prepare_numbered_step_images(scenes)

        png = render_step_plan_png(images)
        pdf = render_step_plan_pdf(images)
        svg = render_step_plan_svg(scenes)

        with Image.open(BytesIO(png)) as image:
            self.assertEqual(image.format, "PNG")
            self.assertEqual(image.size, (1192, 608))
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertIn(b"<svg", svg)


if __name__ == "__main__":
    unittest.main()
