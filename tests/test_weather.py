
from datetime import datetime, timedelta
from backend import weather
from unittest import TestCase, main, mock

class WeatherTests(TestCase):
    def fixture(self):
        at = datetime(2026, 12, 20, 15)
        hourly = {"time": [(at + timedelta(hours=i)).isoformat(timespec="minutes") for i in range(-24, 2)],
                  "rain": [0.5] * 26, "showers": [0.25] * 26}
        hourly["rain"][25] = 100
        hourly["rain"][0] = 100
        return [{"results": [{"latitude": 31.3, "longitude": 75.5, "name": "Jalandhar", "admin1": "Punjab", "country": "India"}]},
                {"current": {"time": "2026-12-20T15:15", "temperature_2m": 24.5, "relative_humidity_2m": 60}, "hourly": hourly}]

    def test_weather(self):
        with mock.patch.object(weather, "_read", side_effect=self.fixture()) as read:
            actual = weather.fetch_weather(" Jalandhar   ")
        self.assertTrue(actual["success"])
        self.assertEqual(actual["rainfall"], 18.0)
        self.assertEqual(actual["location"], "Jalandhar, Punjab, India")
        self.assertEqual(actual["temperature"], 24.5)
        self.assertEqual(read.call_count, 2)

    def test_incomplete_rain_not_replaced_by_zero(self):
        replies = self.fixture()
        replies[1]["hourly"]["rain"][1] = None
        with mock.patch.object(weather, "_read", side_effect=replies):
            self.assertFalse(weather.fetch_weather("Jalandhar")["success"])

    def test_no_match(self):
        with mock.patch.object(weather, "_read", return_value={}):
            self.assertFalse(weather.fetch_weather("Not a place")["success"])

    def test_timeout(self):
        with mock.patch.object(weather, "urlopen", side_effect=TimeoutError) as get:
            self.assertFalse(weather.fetch_weather("Jalandhar")["success"])
        self.assertEqual(get.call_args.kwargs["timeout"], 6)

    def test_invalid_input_does_not_call_provider(self):
        with mock.patch.object(weather, "_read") as read:
            self.assertFalse(weather.fetch_weather(" ")["success"])
        read.assert_not_called()

if __name__ == "__main__":
    main()
