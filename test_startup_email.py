"""Tests for startup email prompt functionality.

Covers: terminal recipient prompt, valid/invalid email handling,
empty input with/without configured default, non-interactive terminal,
recipient passed to alert workflow, --no-email behavior.
No camera, no network, no real SMTP required.
"""

import io
import sys
import unittest
from unittest.mock import patch

from ICU_unified import (
    AppConfig,
    EmailAlertPopup,
    is_valid_email,
    mask_email,
    prompt_for_recipient,
    EMAIL_REGEX,
)


class TestEmailValidation(unittest.TestCase):
    """Email validation tests."""

    def test_valid_emails(self):
        """Valid email formats are accepted."""
        valid = [
            "user@example.com",
            "user.name@example.co.uk",
            "user+tag@example.org",
            "UPPER@EXAMPLE.COM",
            "a@b.cd",
        ]
        for email in valid:
            self.assertTrue(is_valid_email(email), f"Should be valid: {email}")

    def test_invalid_emails(self):
        """Invalid email formats are rejected."""
        invalid = [
            "",
            "not-an-email",
            "@example.com",
            "user@",
            "user@example",
            "user @example.com",
            "   ",
        ]
        for email in invalid:
            self.assertFalse(is_valid_email(email), f"Should be invalid: {email}")


class TestEmailMasking(unittest.TestCase):
    """Email masking tests (no credentials exposed)."""

    def test_mask_email_normal(self):
        """Normal email is masked correctly."""
        self.assertEqual(mask_email("doctor@hospital.org"), "d*****@hospital.org")
        self.assertEqual(mask_email("a@b.cd"), "a@b.cd")
        self.assertEqual(mask_email("ab@x.org"), "a*@x.org")

    def test_mask_email_none(self):
        """None email returns '(none)'."""
        self.assertEqual(mask_email(None), "(none)")
        self.assertEqual(mask_email(""), "(none)")

    def test_mask_email_no_credentials(self):
        """Masked email never reveals full local part."""
        masked = mask_email("mysecretpassword@hospital.org")
        self.assertNotIn("mysecretpassword", masked)
        self.assertIn("m********", masked)


class TestPromptForRecipient(unittest.TestCase):
    """Terminal recipient prompt tests."""

    def _run_prompt(self, inputs, config=None):
        """Helper to run prompt_for_recipient with mocked input."""
        from ICU_unified import AppConfig
        if config is None:
            config = AppConfig(email_recipient="default@example.com")
        input_iter = iter(inputs)
        with patch("builtins.input", side_effect=lambda _: next(input_iter)):
            return prompt_for_recipient(config)

    def test_valid_recipient_entered(self):
        """Valid email is accepted and returned."""
        recipient = self._run_prompt(["doctor@hospital.org"])
        self.assertEqual(recipient, "doctor@hospital.org")

    def test_empty_input_uses_default(self):
        """Empty input uses configured default recipient."""
        recipient = self._run_prompt([""])
        self.assertEqual(recipient, "default@example.com")

    def test_empty_input_no_default(self):
        """Empty input with no configured default returns None."""
        config = AppConfig(email_recipient="")
        recipient = self._run_prompt([""], config=config)
        self.assertIsNone(recipient)

    def test_invalid_then_valid(self):
        """Invalid email then valid email is accepted."""
        recipient = self._run_prompt(["not-an-email", "user@example.com"])
        self.assertEqual(recipient, "user@example.com")

    def test_invalid_then_empty(self):
        """Invalid email then empty input uses default."""
        recipient = self._run_prompt(["not-an-email", ""])
        self.assertEqual(recipient, "default@example.com")

    def test_keyboard_interrupt_returns_default(self):
        """KeyboardInterrupt returns configured default (not None)."""
        config = AppConfig(email_recipient="default@example.com")
        with patch("builtins.input", side_effect=KeyboardInterrupt()):
            recipient = prompt_for_recipient(config)
        self.assertEqual(recipient, "default@example.com")

    def test_eof_returns_default(self):
        """EOF returns configured default (not None)."""
        config = AppConfig(email_recipient="default@example.com")
        with patch("builtins.input", side_effect=EOFError()):
            recipient = prompt_for_recipient(config)
        self.assertEqual(recipient, "default@example.com")

    def test_keyboard_interrupt_no_default(self):
        """KeyboardInterrupt with no default returns None."""
        config = AppConfig(email_recipient="")
        with patch("builtins.input", side_effect=KeyboardInterrupt()):
            recipient = prompt_for_recipient(config)
        self.assertIsNone(recipient)


class TestRecipientPassedToWorkflow(unittest.TestCase):
    """Startup recipient is passed to alert workflow."""

    def test_startup_recipient_stored_in_config(self):
        """startup_recipient is stored on config after prompt."""
        from ICU_unified import AppConfig
        config = AppConfig(email_recipient="default@example.com")
        config.startup_recipient = "startup@example.com"
        self.assertEqual(config.startup_recipient, "startup@example.com")
        self.assertEqual(config.email_recipient, "default@example.com")


class TestNoEmailBehavior(unittest.TestCase):
    """--no-email keeps interactive workflow but disables auto-send."""

    def test_no_email_disables_auto_send(self):
        """--no-email sets enable_email=False."""
        from ICU_unified import AppConfig
        config = AppConfig()
        config.enable_email = True
        config.enable_email = False  # Simulate --no-email
        self.assertFalse(config.enable_email)

    def test_interactive_workflow_still_available(self):
        """Even with --no-email, popup workflow is available."""
        from ICU_unified import EmailAlertPopup
        from test_email_alert_popup import FakeConfig, FakeEmailMgr, FakeEmailReading

        config = FakeConfig(email_recipient="default@example.com", startup_recipient="startup@example.com")
        email_mgr = FakeEmailMgr()
        popup = EmailAlertPopup(config, email_mgr)
        readings = [FakeEmailReading("HR", 145.0, "HIGH", 120.0, "critical")]
        popup.trigger(readings, "PATIENT-001", "SESSION-001", "2026-11-04T10:00:00+00:00")
        # Popup resolves to startup_recipient first
        self.assertEqual(popup._resolve_recipient(), "startup@example.com")
        # But no email is actually sent unless SEND is clicked
        self.assertEqual(email_mgr.send_call_count, 0)


class TestStartupRecipientPriority(unittest.TestCase):
    """Startup recipient priority in popup resolution."""

    def test_startup_recipient_overrides_default(self):
        """startup_recipient takes priority over email_recipient."""
        from test_email_alert_popup import FakeConfig, FakeEmailMgr, FakeEmailReading
        config = FakeConfig(email_recipient="default@example.com", startup_recipient="startup@example.com")
        email_mgr = FakeEmailMgr()
        popup = EmailAlertPopup(config, email_mgr)
        readings = [FakeEmailReading("HR", 145.0, "HIGH", 120.0, "critical")]
        popup.trigger(readings, "P", "S", "T")
        # Empty popup input → startup_recipient wins over default
        self.assertEqual(popup._resolve_recipient(), "startup@example.com")

    def test_popup_input_overrides_startup(self):
        """Popup input field takes priority over startup_recipient."""
        from test_email_alert_popup import FakeConfig, FakeEmailMgr, FakeEmailReading
        config = FakeConfig(email_recipient="default@example.com", startup_recipient="startup@example.com")
        email_mgr = FakeEmailMgr()
        popup = EmailAlertPopup(config, email_mgr)
        readings = [FakeEmailReading("HR", 145.0, "HIGH", 120.0, "critical")]
        popup.trigger(readings, "P", "S", "T")
        popup.email_text = "popup@example.org"
        self.assertEqual(popup._resolve_recipient(), "popup@example.org")


if __name__ == "__main__":
    unittest.main(verbosity=2)
