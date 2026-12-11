from __future__ import annotations

from typing import Dict, Text, Any, List

from rasa.engine.graph import GraphComponent, ExecutionContext
from rasa.engine.recipes.default_recipe import DefaultV1Recipe
from rasa.engine.storage.resource import Resource
from rasa.engine.storage.storage import ModelStorage
from rasa.shared.nlu.training_data.message import Message
from rasa.shared.nlu.training_data.training_data import TrainingData
from rasa.shared.nlu.constants import ENTITIES, TEXT
from rasa.nlu.extractors.extractor import EntityExtractorMixin

import os
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

import logging

logger = logging.getLogger(__name__)


@DefaultV1Recipe.register(
    [DefaultV1Recipe.ComponentType.ENTITY_EXTRACTOR], is_trainable=False,
)
class SentimentAnalyzer(GraphComponent, EntityExtractorMixin):
    """Sentiment Analyzer which uses Vader.

    Changes compared to the original version:
    - the label is derived from VADER's compound score (-1 .. +1) and a
      threshold, instead of the largest of the pos/neu/neg proportions
      (neutral words made almost every sentence "neu");
    - a small hotel-domain lexicon extends VADER (e.g. "slow", "overpriced");
    - the analyzer is created once, and errors are logged instead of hidden.
    """

    def __init__(self, config: Dict[Text, Any]) -> None:
        """Initialize Sentiment Analyzer."""
        self._config = {**self.get_default_config(), **(config or {})}
        self._analyzer = None

    @staticmethod
    def get_default_config() -> Dict[Text, Any]:
        """The component's default config (see parent class for full docstring)."""
        return {
            # |compound| below this value is labelled "neu"
            "threshold": 0.15,
            # words VADER does not know (or scores differently) in a hotel context
            "lexicon": {
                "slow": -1.5, "long": -0.8, "overpriced": -1.8, "noisy": -1.2,
                "dirty": -1.8, "cold": -0.8, "late": -1.0, "closed": -0.8,
                "smelled": -1.0, "damaged": -1.5, "limited": -1.2,
                "spotless": 2.0, "modern": 1.2,
                "okay": 0.0, "ok": 0.0, "average": 0.0,
            },
        }

    @classmethod
    def create(
        cls,
        config: Dict[Text, Any],
        model_storage: ModelStorage,
        resource: Resource,
        execution_context: ExecutionContext,
    ) -> GraphComponent:
        """Creates a new component."""
        return cls(config)

    def train(self, training_data: TrainingData) -> Resource:
        """Not needed, because the model is pretrained"""

    def _get_analyzer(self) -> SentimentIntensityAnalyzer:
        if self._analyzer is None:
            nltk.data.path.insert(0, os.path.expanduser("~/nltk_data"))
            analyzer = SentimentIntensityAnalyzer()
            analyzer.lexicon.update(self._config.get("lexicon") or {})
            self._analyzer = analyzer
        return self._analyzer

    def process(self, messages: List[Message]) -> List[Message]:
        threshold = self._config.get("threshold", 0.15)

        for message in messages:
            try:
                analyzer = self._get_analyzer()
                compound = analyzer.polarity_scores(message.get(TEXT) or "")["compound"]

                if compound >= threshold:
                    label, confidence = "pos", compound
                elif compound <= -threshold:
                    label, confidence = "neg", -compound
                else:
                    label, confidence = "neu", 1 - abs(compound)

                entity = {
                    "entity": "sentiment",
                    "extractor": "sentiment_extractor",
                    "value": label,
                    "confidence": round(confidence, 3),
                }
                message.set(
                    ENTITIES, message.get(ENTITIES, []) + [entity], add_to_output=True
                )
                logger.info(message.data)
            except Exception:
                logger.exception("Sentiment analysis failed")

        return messages
