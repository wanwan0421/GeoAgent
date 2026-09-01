import unittest
from unittest.mock import MagicMock, patch

from agents.store import UserPreferenceStore


class UserPreferenceStoreTests(unittest.TestCase):
    def test_only_scalar_behavior_preferences_are_kept(self):
        normalized = UserPreferenceStore._normalize_group(
            {
                "language": "zh-CN",
                "confirm_before_model_change": True,
                "ignored_nested": {"unsafe": "value"},
                "": "ignored",
            }
        )

        self.assertEqual(
            normalized,
            {
                "language": "zh-CN",
                "confirm_before_model_change": True,
            },
        )

    @patch("agents.store.MongoClient")
    def test_uses_one_user_document_with_two_preference_groups(self, mongo_client):
        collection = MagicMock()
        collection.find_one.return_value = {
            "interaction": {"language": "zh-CN"},
            "workflow": {"confirm_before_model_change": True},
        }
        database = MagicMock()
        database.__getitem__.return_value = collection
        mongo_client.return_value.__getitem__.return_value = database

        store = UserPreferenceStore("mongodb://example", "geoagent")
        preferences = store.get_user_preferences("user-1")

        collection.create_index.assert_called_once_with(
            [("userId", 1)],
            name="userId_1",
            unique=True,
        )
        self.assertEqual(preferences["interaction"]["language"], "zh-CN")
        self.assertTrue(preferences["workflow"]["confirm_before_model_change"])


if __name__ == "__main__":
    unittest.main()
