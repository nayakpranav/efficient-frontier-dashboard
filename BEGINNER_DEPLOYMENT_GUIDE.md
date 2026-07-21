# Beginner Deployment Guide

This guide assumes no GitHub, Python, command-line, or web-development experience.

## Part A — Prepare the files

1. Download `Efficient_Frontier_Streamlit_App_GitHub_Ready.zip`.
2. Right-click the ZIP file and choose **Extract All**.
3. Open the extracted folder.
4. Confirm that you can see at least:
   - `streamlit_app.py`
   - `analysis_engine.py`
   - `requirements.txt`
   - `README.md`
   - `.streamlit` folder
   - `tests` folder
   - `notebooks` folder
5. Do not upload the ZIP as one unopened file. GitHub and Streamlit need the extracted files.

## Part B — Create a GitHub account

1. Open `https://github.com`.
2. Click **Sign up**.
3. Enter your email address, create a password, and choose a username.
4. Complete GitHub's verification process.
5. Open the verification email from GitHub and verify the address.
6. Sign in to GitHub.

## Part C — Create the repository

1. In GitHub, click the **+** symbol in the upper-right corner.
2. Click **New repository**.
3. Repository name: `efficient-frontier-dashboard`.
4. Description: `Interactive multi-horizon efficient-frontier comparator`.
5. Select **Public**. This makes deployment and sharing simplest.
6. Do not add another README, `.gitignore`, or license because those files are already supplied.
7. Click **Create repository**.

## Part D — Upload the supplied files

1. On the empty repository page, click **uploading an existing file**. If the repository is not empty, click **Add file → Upload files**.
2. Open the extracted package folder in File Explorer.
3. Select all files and folders inside it. Upload the contents, not the outer folder itself.
4. Drag the selected items onto the GitHub upload area.
5. Wait until every item appears in the upload list.
6. Scroll down to **Commit changes**.
7. Commit message: `Initial Streamlit app`.
8. Click **Commit changes**.
9. Return to the repository's main page.
10. Confirm that `streamlit_app.py`, `analysis_engine.py`, `requirements.txt`, and `.streamlit` are present.

## Part E — Create and connect Streamlit Community Cloud

1. Open `https://share.streamlit.io`.
2. Click **Continue to sign-in**.
3. Choose **Continue with GitHub**.
4. Authorise Streamlit to access your public repositories.
5. If prompted, click **Connect GitHub account** and then **Authorize streamlit**.

## Part F — Deploy the app

1. In Streamlit Community Cloud, click **Create app**.
2. Choose the option indicating that you already have an app in a repository.
3. Repository: select `YOUR_GITHUB_USERNAME/efficient-frontier-dashboard`.
4. Branch: `main`.
5. Main file path: `streamlit_app.py`.
6. Choose an app URL, for example `pranav-efficient-frontier` if available.
7. Open **Advanced settings**.
8. Select Python **3.12**.
9. Do not enter any secrets; this version has no API key.
10. Click **Deploy**.
11. Wait while Streamlit installs the packages in `requirements.txt` and starts the app.

## Part G — First test

1. Open the app URL shown by Streamlit.
2. In the sidebar, enter `KO, PEP`.
3. Select horizons `1, 3, 5, 10`.
4. Risk-free-rate mode: **Fixed**.
5. Fixed rate: `3.0`.
6. Covariance estimator: **Ledoit–Wolf**.
7. Mixed-currency handling: **Auto**.
8. Base currency: `USD` for KO versus PEP.
9. Preset: **Quick** for the first test.
10. Click **RUN PORTFOLIO ANALYSIS**.
11. Inspect the tabs and download the complete ZIP from **HTML & downloads**.
12. Then repeat with **Standard**.

## Part H — Share the application

1. Open the deployed app.
2. Click **Share** in the upper-right corner.
3. Click **Copy link**.
4. Send the `streamlit.app` link to your friends.
5. Your friends only need a browser. They do not need Python, Colab, or GitHub.

## Part I — Update the application later

1. Open the GitHub repository.
2. Open the file that needs editing.
3. Click the pencil icon.
4. Make the change and click **Commit changes**.
5. Streamlit detects the GitHub change and updates the deployed app automatically.

## Common failures

### The deployment says a package is missing

Open `requirements.txt` on GitHub and confirm it was uploaded at the repository root.

### The app cannot import `analysis_engine`

Confirm `analysis_engine.py` and `streamlit_app.py` are in the same repository folder.

### Yahoo Finance returns no data or a rate-limit error

Wait several minutes and rerun. Test exact Yahoo Finance symbols. Use suffixes such as `.DE`, `.L`, or `.F` where necessary.

### Mixed-currency comparison fails

Choose **Convert to one base currency** and enter a three-letter code such as `EUR` or `USD`. Confirm that Yahoo Finance supports the required FX pair.

### Full Research is slow

Use Quick or Standard. Public free hosting has finite CPU and memory. Full Research can be computationally expensive with five tickers and many horizons.

### The app becomes inactive

Community Cloud apps can sleep when unused. Opening the URL normally wakes the app.

## Official references

- GitHub repository creation: `https://docs.github.com/en/repositories/creating-and-managing-repositories/creating-a-new-repository`
- Streamlit deployment: `https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy`
- Connect GitHub: `https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/connect-your-github-account`
- Share an app: `https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app`
