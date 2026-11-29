# Deploying the website

There are three free options. Hugging Face Spaces is recommended because it builds the
Dockerfile, so the website runs the C++ engine.

## Option 1: Hugging Face Spaces (recommended, runs C++)

1. Create an account at huggingface.co, then **New Space**.
2. Choose **Docker** as the SDK and **Blank** as the template.
3. Push this repository to the Space:
   ```bash
   git remote add space https://huggingface.co/spaces/YOUR-USERNAME/orderbook-lab
   git push space main
   ```
   Hugging Face asks for an access token as the password (Settings → Access Tokens, with write access).
4. The Space needs a short header at the top of its README. Add these lines to the very
   top of `README.md` in the Space (you can keep them out of the GitHub copy):
   ```yaml
   ---
   title: Order Book Lab
   emoji: 📖
   sdk: docker
   app_port: 7860
   ---
   ```
5. Wait for the build to finish. The About tab on the site should say **C++ (lobcore)**.

## Option 2: Render (runs C++)

1. Go to render.com, **New → Web Service**, and connect your GitHub repository.
2. Choose **Docker** as the runtime. Render sets `$PORT`, which the Dockerfile uses.
3. Pick the free instance type and deploy. Free instances sleep when idle, so the first
   visit after a while takes a minute.

## Option 3: Streamlit Community Cloud (Python engine only)

1. Go to share.streamlit.io and sign in with GitHub.
2. **New app**, select the repository, branch `main` and file `app/streamlit_app.py`.
3. Deploy. It installs `requirements.txt` and uses the Python fallback engine, which is
   slower but gives identical results.

## After deploying

Put the live link at the top of `README.md` and add a screenshot of the Execution tab.
