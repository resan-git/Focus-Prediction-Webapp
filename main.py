import joblib
import pandas as pd
from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse

app = FastAPI()

# Setup templates directory
templates = Jinja2Templates(directory="templates")

# Load the trained pipeline
model = joblib.load("focus_pipeline.pkl")

@app.get("/", response_class=HTMLResponse)
async def read_form(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context={"prediction": None})

@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    primary_task: str = Form(...),
    distraction_source: str = Form(...),
    time_of_day: str = Form(...),
    location: str = Form(...),
    distraction_frequency_per_hour: int = Form(...),
    focus_loss_duration_minutes: int = Form(...),
    uses_focus_tool: str = Form(...)
):
    # Prepare the input data in the exact same format as training
    input_df = pd.DataFrame([{
        "primary_task": primary_task,
        "distraction_source": distraction_source,
        "time_of_day": time_of_day,
        "location": location,
        "distraction_frequency_per_hour": distraction_frequency_per_hour,
        "focus_loss_duration_minutes": focus_loss_duration_minutes,
        "uses_focus_tool": uses_focus_tool
    }])

    # Make prediction
    prediction = model.predict(input_df)[0]
    
    # Map the numeric prediction back to a human-readable string if necessary
    label = "Focused" if prediction == 1 else "Distracted"

    # return templates.TemplateResponse("index.html", {
    #     "request": request, 
    #     "prediction": result,
    #     "form_data": input_df.to_dict(orient='records')[0]
    # })
    return templates.TemplateResponse(request=request, name="index.html", context={"prediction": label})

