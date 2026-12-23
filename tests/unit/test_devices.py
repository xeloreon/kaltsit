"""Device description for startup logging (no PortAudio needed with fakes)."""

from __future__ import annotations

import unittest

from kaltsit.local_gateway.devices import describe_device


def fake_query(**kwargs):
    assert kwargs == {"kind": "input"}
    return {
        "name": "fifine SC8 Chat: USB Audio (hw:2,0)",
        "hostapi": 0,
        "index": 5,
        "default_samplerate": 44100.0,
        "max_input_channels": 1,
        "max_output_channels": 2,
    }


def fake_hostapis(index):
    assert index == 0
    return {"name": "ALSA"}


class TestDescribeDevice(unittest.TestCase):
    def test_reports_name_api_index_rate_and_channels(self):
        self.assertEqual(
            describe_device("input", query=fake_query, hostapis=fake_hostapis),
            "fifine SC8 Chat: USB Audio (hw:2,0) [ALSA, index 5, 44100 Hz, 1 ch]",
        )

    def test_output_uses_output_channels(self):
        def query(kind):
            info = fake_query(kind="input")
            info["max_output_channels"] = 2
            return info

        self.assertTrue(
            describe_device("output", query=query, hostapis=fake_hostapis).endswith("2 ch]")
        )

    def test_default_device_is_marked(self):
        def query(kind):
            info = fake_query(kind="input")
            info["name"] = "default"
            return info

        self.assertTrue(
            describe_device("input", query=query, hostapis=fake_hostapis).endswith(
                "(system default)"
            )
        )

    def test_pinned_device_is_described_instead_of_the_default(self):
        def query(device=None, **kwargs):
            info = fake_query(kind="input")
            info.update(name="hw:2,0", index=5)
            return info

        self.assertIn(
            "hw:2,0", describe_device("input", "hw:2,0", query=query, hostapis=fake_hostapis)
        )

    def test_failure_is_reported_not_raised(self):
        def boom(**kwargs):
            raise OSError("PortAudio library not found")

        self.assertEqual(
            describe_device("input", query=boom, hostapis=fake_hostapis),
            "unavailable (PortAudio library not found)",
        )


if __name__ == "__main__":
    unittest.main()
