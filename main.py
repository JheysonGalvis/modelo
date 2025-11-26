from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from sklearn.linear_model import LinearRegression
import numpy as np

app = FastAPI()

# Conectar carpetas de templates y CSS
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

# Modelo con datos
calor = np.array([10, 20, 30]).reshape(-1, 1)
helados = np.array([1, 2, 3])

modelo = LinearRegression()
modelo.fit(calor, helados)

@app.get("/")
def home(request: Request):
    return templates.TemplateResponse("index.html", {
        "request": request,
        "resultado": None
    })

@app.post("/predecir")
def predecir(request: Request, temperatura: float = Form(...)):
    prediccion = modelo.predict([[temperatura]])[0]
    return templates.TemplateResponse("index.html", {
        "request": request,
        "resultado": round(prediccion, 1),
        "temperatura_ingresada": temperatura
    })
