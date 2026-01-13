"""
Swiss Tourism FAQ - Sample Knowledge Base for Apertus Workshop

This demonstrates how to build a RAG system using Infomaniak's AI APIs:
- Embeddings (Qwen3-Embedding-8B)
- Reranker (Qwen3-Reranker-0.6B)
- Chat (Apertus-70B-Instruct)
"""

# Swiss Tourism FAQ Knowledge Base
FAQ_DATA = [
    {
        "id": 1,
        "question": "What is the best time to visit Switzerland?",
        "answer": "The best time to visit Switzerland depends on your interests. For skiing and winter sports, December to March is ideal. For hiking and outdoor activities, June to September offers warm weather and clear trails. Spring (April-May) brings beautiful flowers, while autumn (September-October) has stunning fall colors and fewer crowds."
    },
    {
        "id": 2,
        "question": "How does the Swiss train system work?",
        "answer": "Switzerland has one of the world's best train systems. The Swiss Travel Pass offers unlimited travel on trains, buses, and boats. Trains are punctual and run frequently. Major routes include the Glacier Express and Bernina Express. You can buy tickets online via SBB or at stations. First class offers more space, but second class is comfortable too."
    },
    {
        "id": 3,
        "question": "What currency is used in Switzerland?",
        "answer": "Switzerland uses the Swiss Franc (CHF). While not in the EU, many tourist areas accept Euros, though change is given in Francs. Credit cards are widely accepted. ATMs are everywhere. Tipping is not mandatory as service is included, but rounding up is appreciated."
    },
    {
        "id": 4,
        "question": "What are the must-see attractions in Zurich?",
        "answer": "Zurich's highlights include the Old Town (Altstadt) with its medieval streets, Grossmunster cathedral, Lake Zurich for boat trips, and Bahnhofstrasse for shopping. The Kunsthaus art museum and Swiss National Museum are excellent. For views, take the funicular to Uetliberg mountain."
    },
    {
        "id": 5,
        "question": "Is Switzerland expensive for tourists?",
        "answer": "Yes, Switzerland is one of the most expensive countries in Europe. Budget tips: eat at Migros or Coop cafeterias, buy the Swiss Travel Pass for transport savings, stay in hostels or Airbnbs, visit free attractions like hiking trails and lake beaches, and cook your own meals when possible."
    },
    {
        "id": 6,
        "question": "What languages are spoken in Switzerland?",
        "answer": "Switzerland has four official languages: German (63%), French (23%), Italian (8%), and Romansh (0.5%). English is widely spoken in tourist areas. The German spoken is Swiss German dialect, quite different from standard German. Signage is usually in the local language plus English."
    },
    {
        "id": 7,
        "question": "How to visit the Matterhorn?",
        "answer": "The Matterhorn is in Zermatt, a car-free village. Take the train to Zermatt, then the Gornergrat railway for stunning views. The Klein Matterhorn cable car reaches 3,883m with year-round skiing. Best views are at sunrise. July-September is ideal for hiking around the mountain."
    },
    {
        "id": 8,
        "question": "What is Swiss chocolate and where to buy it?",
        "answer": "Swiss chocolate is world-famous for its smoothness and quality. Top brands include Lindt, Toblerone, Cailler, and Laderach. Visit the Lindt Home of Chocolate in Zurich or Maison Cailler in Broc for factory tours. Buy at supermarkets for good prices, or specialty shops for artisan varieties."
    },
    {
        "id": 9,
        "question": "Can I swim in Swiss lakes?",
        "answer": "Yes! Swiss lakes have excellent water quality and swimming is popular. Lake Zurich, Lake Geneva, and Lake Lucerne have public beaches and 'badis' (swimming areas). Water is cold even in summer (18-24C). Many cities have river swimming too, like in Bern's Aare river."
    },
    {
        "id": 10,
        "question": "What is fondue and where to try it?",
        "answer": "Fondue is melted cheese served in a communal pot with bread cubes for dipping. Classic varieties include moitie-moitie (Gruyere and Vacherin) and Appenzeller. Try it in Geneva's Old Town, Zurich's Zeughauskeller, or any traditional restaurant. Winter is the traditional season, though it's served year-round."
    },
    {
        "id": 11,
        "question": "Do I need a visa to visit Switzerland?",
        "answer": "Switzerland is part of the Schengen Area. EU/EFTA citizens need only an ID card. US, UK, Canada, Australia citizens can stay 90 days visa-free. Other nationalities should check Swiss embassy requirements. From 2025, ETIAS authorization is required for visa-exempt travelers."
    },
    {
        "id": 12,
        "question": "What are the best hiking trails in Switzerland?",
        "answer": "Top trails include: Eiger Trail (Grindelwald), Oeschinensee Lake (Kandersteg), Five Lakes Walk (Zermatt), Via Alpina across the country, and Rigi Queen of Mountains. Trails are well-marked with yellow signs. SwitzerlandMobility app provides detailed routes. Difficulty is marked by color: yellow (easy), white-red-white (mountain), blue-white (alpine)."
    },
    {
        "id": 13,
        "question": "How safe is Switzerland for tourists?",
        "answer": "Switzerland is extremely safe with low crime rates. Normal precautions apply in cities: watch for pickpockets in crowded areas, keep valuables secure. Mountain safety is important: check weather forecasts, stay on marked trails, inform someone of your plans. Emergency number is 112 for all services."
    },
    {
        "id": 14,
        "question": "What is the Glacier Express?",
        "answer": "The Glacier Express is a panoramic train journey between Zermatt and St. Moritz, taking 8 hours through 91 tunnels and 291 bridges. It crosses the Oberalp Pass at 2,033m. Book ahead for window seats. The Excellence Class offers premium service with 5-course meals. Runs year-round but reserve in summer."
    },
    {
        "id": 15,
        "question": "Where can I see the Alps in Switzerland?",
        "answer": "The Swiss Alps cover 60% of the country. Best viewing spots: Jungfraujoch (Top of Europe at 3,454m), Schilthorn (360-degree views), Pilatus near Lucerne, Titlis with glacier access, and the Matterhorn area. Many peaks accessible by cable car, funicular, or cogwheel railway year-round."
    }
]

def get_documents():
    """Return FAQ documents formatted for embedding/search."""
    return [f"Q: {item['question']}\nA: {item['answer']}" for item in FAQ_DATA]

def get_document_by_index(index):
    """Get full FAQ item by index."""
    return FAQ_DATA[index]