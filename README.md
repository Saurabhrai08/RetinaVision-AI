# Fundus screening research website

Run from this folder:

    python -m pip install -r requirements.txt
    python -m uvicorn app:app --host 127.0.0.1 --port 8765

Then open http://127.0.0.1:8765. On Windows, start-website.cmd also launches the local server and opens the browser. Keep the server running while using the site.

Select a JPEG, PNG, or WebP fundus photo, then choose Analyze image. The app estimates vessel density and runs the fitted experimental classifier on the same computer. Images are processed in memory. The site displays a research score and threshold comparison. It cannot rule out glaucoma or establish a diagnosis.

The vessel model and preprocessing are from the original Glaucoma_screening notebook. The classifier reproduces the fitted one-feature scaler and logistic regression from the screening artifact. The REFUGE images and labels are excluded from this distribution.
 
The workflow report displays the green channel, a CLAHE comparison preview, predicted vessel probabilities, the binary mask, and a vessel skeleton. CLAHE is for visualization. The score uses the original green-channel preprocessing verified against the saved batch. Vessel density is the classifier's sole input. Calibre in resized pixels, tortuosity, and branch junctions are exploratory mask measurements.
