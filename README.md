# CropHealthAI

**[Try the interview demo](https://crophealth-field-desk.cleverknack256.chatgpt.site)** · [Full Streamlit app](https://crophealthai-app.streamlit.app/)

The interview demo opens without a sleeping server. Leaf photos are processed in the browser; its first scan downloads the trained model.

A crop screening workbench for cashew, cassava, maize, and tomato. Scan a photo or a bundled sample, check city weather, and compare conditions with the risk simulator. Model output and weather are decision aids, not a confirmed diagnosis.

- **Weather:** The educational demo uses [Open-Meteo](https://open-meteo.com/) for city-level estimates. Rain is the sum over the last 24 completed hours. No API key is required. Only the city you submit is sent to the provider, and manual weather controls remain available.
- **Startup:** The home page, image preparation, weather, and simulator don't wait for the model service. Streamlit Community Cloud may show a wake-up button after inactivity. The first photo scan may also need time to start the free Render backend.
- **Local preview:** In a virtual environment, run `pip install -r frontend/requirements.txt` and `streamlit run frontend/Home.py`. To enable scanning and history, run the API separately using the root backend requirements and `python start_backend.py`. Set `BACKEND_URL` to your API URL if it is not running on localhost port 8000.
