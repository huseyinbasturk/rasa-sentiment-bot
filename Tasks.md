Sentiment-aware conversational agent with Rasa: solutions and observations
Summary
The original bot detected clear sentiment correctly, but its sentiment rule (largest of VADER's pos/neu/neg proportions) labels most real feedback as neutral. I replaced it with VADER's compound score, a threshold and a small hotel lexicon.
The NLU pipeline is only pretrained (spaCy) features plus a custom rule-based sentiment component. Domain-specific entities need annotated training data (the service entity).
The Sunrise Group feedback bot (greet → feedback → sentiment-dependent thank-you → goodbye) works for positive, negative and neutral feedback. Known limits: one sentiment label per message, and no handling of off-topic input.
Task 3: Chat with the bot and examine the sentiment
3.1 Confidence scores (original bot, rasa shell nlu)

rasa run does not log NLU scores by default, so I used rasa shell nlu --model ./models.

Utterance	Intent (confidence)	Sentiment (confidence)
I am great	mood_user (0.854)	pos (0.804)
i am not bad	mood_user (0.739)	pos (0.588)
i am sad	mood_user (0.837)	neg (0.756)
i am not sure	mood_user (0.696)	neu (0.505)
i am sasd (typo)	mood_user (0.807)	neu (1.0)

After adding negated examples ("not sure", "not bad", "not great", ...) to mood_user and retraining, the intent confidence improved slightly: "i am not bad" 0.739 → 0.761 and "I am not sure" 0.742 (the competing deny score dropped from about 0.15 to 0.13). The sentiment values did not change, because they come from the VADER rule and not from training data. Clear phrases ("great", "sad") stayed at about 0.85.

3.2 Did the response match the sentiment? (widget)
User says	Detected sentiment	Bot reply	Match?
i am great	pos	"Great, carry on!"	Yes
i am not bad	pos	"Great, carry on!"	Yes
i am sad	neg	"Here is something to cheer you up:" (+ image link)	Mostly
i am not sure	neu	"Well, it's nice to meet you!"	No (a greeting, not a reply to uncertainty)
"i am doing the exercise but internet is not the best"	neu	"Well, it's nice to meet you!"	No
"i want to have a pizza"	neu	"Well, it's nice to meet you!"	No

Every reply was followed by "Did that help you?", also after the happy ones. rasa train had warned about a story conflict: after utter_response_sentiment the stories predicted different next actions (action_listen in the happy path, utter_did_that_help in the sad paths), and a text slot only tells the policy "set or not set", not pos/neg/neu.

3.3 What I updated
Sentiment rule (components/sentiment.py). The original took the largest of VADER's proportions pos/neu/neg. Neutral words dominate, so "I was very happy with my stay!" and "It was a horrible experience… I will never recommend this hotel!" both came out neu. The new rule uses the compound score with a ±0.15 threshold, plus a small hotel lexicon ("slow", "overpriced", "noisy", "limited", ...). On 47 hotel feedback phrases that I wrote myself, the old rule gave 18/47 correct and the new one 44/47. This was measured with the vaderSentiment package, and the lexicon was tuned on the same phrases, so the figure is optimistic.
Neutral reply and stories. The neutral text was replaced, and all paths now follow the same action sequence, so there is no conflict.
Negated phrases were added to the training data (see 3.1).
Not done: a fallback for off-topic text (see 5.4).
3.4 How the sentiment entity enhances the bot's responses
The custom component SentimentAnalyzer runs VADER on every message and adds an entity sentiment with the value pos, neg or neu.
In domain.yml the slot sentiment_type has a from_entity mapping for sentiment, so the entity value is stored in the slot.
The response utter_thank_you_feedback has conditional variants: each checks the value of sentiment_type, so the same action produces a positive, negative or neutral text.
The stories carry the entity and slot events, so the dialogue policies learn the flow.

The dialogue flow is the same for every sentiment, and only the wording adapts. Sentiment is therefore added without extra intents or stories for each mood.

Task 4: The NLU pipeline
4.1 Pipeline order (config.yml)
#	Component	Role
1	SpacyNLP (en_core_web_md)	loads the pretrained spaCy model
2	SpacyTokenizer	splits text into tokens
3	SpacyFeaturizer	pretrained dense word vectors
4	components.sentiment.SentimentAnalyzer	custom: VADER → sentiment entity
5	SpacyEntityExtractor	pretrained NER (PERSON, GPE, DATE, MONEY, ...)
6	CRFEntityExtractor	trained on our annotated entities (service)
7	EntitySynonymMapper	maps entity values to synonyms
8	SklearnIntentClassifier	intent from the spaCy vectors
9	ResponseSelector	FAQ-style retrieval intents (unused here)

The order matters: SpacyNLP must come first and the tokenizer before the featurizer. The classifier needs the featurizer's output. Only pretrained features are used (no CountVectorsFeaturizer), so there are no domain-specific features in this pipeline.

4.2 Entity test (original model)
Phrase	Entities (type: value, extractor)
My name is Anna and I stayed in Zurich on Monday	PERSON: Anna, GPE: Zurich, DATE: Monday (SpacyEntityExtractor); sentiment: neu
The breakfast at Hilton Basel was great	GPE: Hilton Basel (Spacy); sentiment: neu
I paid 200 francs for two nights	MONEY: 200 francs, DATE: two nights (Spacy); sentiment: neu
I want to have a pizza	sentiment: neu only

Entity types found: the pretrained spaCy types PERSON, GPE, DATE and MONEY, and the custom sentiment. The CRF extractor found nothing, since there were no annotated entities.

Observations:

"Hilton Basel" is tagged GPE (a place) although it is a hotel. The general-purpose NER does not know the domain, which is why we train service.
"The breakfast at Hilton Basel was great" was neu with the original sentiment rule, although "great" is positive. With the new rule it is pos (0.625).
spaCy entities are not in the domain, so Rasa warns and ignores them for dialogue.
Task 5: Sentiment-aware customer service bot for Sunrise Group
5.1 Changes
domain.yml: intents greet, goodbye, feedback; entities sentiment and service; slots sentiment_type and service; responses utter_greet, utter_ask_feedback, utter_thank_you_feedback (variants pos / neg / neu plus a default) and utter_goodbye. Unused intents and responses (mood, affirm, deny, bot challenge, cheer-up image) were removed.
data/nlu.yml: 13 greet, 12 goodbye and 53 feedback examples with [..](service) annotations (positive, negative, neutral and mixed). No example appears in two intents.
data/stories.yml: happy, sad and neutral paths, each also with a service mentioned. Every path is greet → utter_greet → utter_ask_feedback → feedback → utter_thank_you_feedback → utter_goodbye.
data/rules.yml: the goodbye rule only.
components/sentiment.py: see 3.3.
tests/test_stories.yml: replaced the old moodbot tests with tests for this bot.
5.2 NLU results (new model)
Phrase	Intent (confidence)	Sentiment	service
Breakfast was delicious.	feedback (0.919)	pos	Breakfast
WiFi was very slow.	feedback (0.890)	neg	WiFi
The valet parking was slow.	feedback (0.914)	neg	parking
I was very happy with my stay!	feedback (0.828)	pos	none
It was a horrible experience, I will never recommend this hotel!	feedback (0.700)	neg	none
I stayed for three nights.	feedback (0.830)	neu	none
The breakfast at Hilton Basel was great	feedback (0.757)	pos	Breakfast
breakfast was nice, wifi is not that good	feedback (0.837)	neu	Breakfast, WiFi
I want to have a pizza	feedback (0.810)	neu	none
5.3 Conversations

Dissatisfied customer

User: hi
Bot:  Hello! Welcome to Sunrise Group.
Bot:  Could you please share your feedback on your stay in our hotel?
User: hey i am telling you my problem i still need to stay here 3 more days
Bot:  Thank you for your feedback! We will try to improve our service.
Bot:  Good bye and we hope to see you again.

Mixed feedback → neutral reply (after adding mixed examples)

User: hi
Bot:  Hello! Welcome to Sunrise Group.
Bot:  Could you please share your feedback on your stay in our hotel?
User: breakfast was nice, wifi is not that good
Bot:  Thank you for taking the time to share your thoughts.
Bot:  Good bye and we hope to see you again.

Failure before adding mixed examples

User: breakfast was nice, wifi is not that good
Bot:  Good bye and we hope to see you again.      <- the thank-you was skipped

The goodbye intent probably won (it was always the runner-up in the NLU output), so the goodbye rule fired and the thank-you never ran. Adding six mixed or multi-clause feedback examples fixed it.

Happy customer: [run hello, then "The breakfast was delicious and I was very happy with my stay!" in the widget and paste the conversation here]

5.4 Observations and limitations
One sentiment per message. "breakfast was nice, wifi is not that good" contains praise and a complaint, but the scores cancel out (about +0.10) and the bot gives the neutral reply. Splitting into clauses and scoring each would fix this.
Off-topic input is treated as feedback. "I want to have a pizza" is classified as feedback (0.81) and gets the neutral thank-you. A confidence threshold cannot separate it from real neutral feedback ("I stayed for three nights" scores 0.83), because the bot has only three intents and has never seen off-topic text. A proposed fix is an out_of_scope intent with examples and a rule that answers it, not implemented.
Confidence values for sentiment are |compound| (for pos and neg) or 1 − |compound| (for neu). They show how strong the sentiment is, not how certain the classifier is. Confidence 1.0 for neu means "no sentiment words found", as with the typo "sasd".
The service name is stored but not used in the reply ("We will try to improve our service"). Naming it would need story branches on the service slot.
VADER limits: it is lexicon-based, so unknown words and negated neutral words ("did not work") are missed. The hotel lexicon covers only the words I tested.
5.5 Run
cd sentiment_bot
export NLTK_DATA="$HOME/nltk_data"
rasa data validate
rasa train
rasa shell nlu --model ./models      # NLU only: intent, confidence, entities
rasa run -p 8080 --cors "*"          # chat widget