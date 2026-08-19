# -*- coding: utf-8 -*-
"""
Servidor web del agente de viajes.
Reutiliza EXACTAMENTE la misma logica que agente.py (cargar ofertas, filtrar,
system prompt, llamar a Gemini). La unica diferencia es la "puerta": en vez de
leer/escribir en la terminal, recibe mensajes por HTTP desde una pagina web.

Ejecutar:
    uvicorn servidor_web:app --reload

Luego abre en el navegador:  http://127.0.0.1:8000

Esta misma estructura (servidor + endpoint que recibe un mensaje y devuelve una
respuesta) es la que despues conectaras a WhatsApp: cambiaras la pagina web por
el webhook de Meta, pero el 'cerebro' de abajo queda igual.
"""

import os
import sys
import csv
import io
import re
import json
import time
import random
import urllib.request
import urllib.parse
import unicodedata
from datetime import datetime

from google import genai
from google.genai import types
from dotenv import load_dotenv

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# CONFIGURACION (se lee de variables de entorno / .env)
# ---------------------------------------------------------------------------
load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
SHEET_ID = os.environ.get("SHEET_ID")
HOJA_OFERTAS = os.environ.get("HOJA_OFERTAS", "OFERTAS")
MODELO = os.environ.get("MODELO", "gemini-3.6-flash")

if not GEMINI_API_KEY:
    sys.exit("ERROR: falta GEMINI_API_KEY")
if not SHEET_ID:
    sys.exit("ERROR: falta SHEET_ID")

# ---------------------------------------------------------------------------
# LOGICA DEL AGENTE
# ---------------------------------------------------------------------------
def cargar_ofertas():
    """
    Lee la hoja OFERTAS de un Google Sheets PUBLICO (de solo lectura) como CSV.
    No requiere credenciales ni navegador: por eso funciona en la nube.
    El Sheet debe estar compartido como 'Cualquier persona con el enlace - Lector'.
    """
    url = (f"https://docs.google.com/spreadsheets/d/{SHEET_ID}"
           f"/gviz/tq?tqx=out:csv&sheet={urllib.parse.quote(HOJA_OFERTAS)}")
    with urllib.request.urlopen(url) as r:
        contenido = r.read().decode("utf-8")
    filas = list(csv.DictReader(io.StringIO(contenido)))
    return filas

def normaliza(texto):
    texto = str(texto).lower()
    texto = unicodedata.normalize("NFD", texto)
    return "".join(c for c in texto if unicodedata.category(c) != "Mn")

# Sinonimos / nombres alternativos que los clientes escriben vs el nombre en el Sheet.
# clave = como lo escribe el cliente (normalizado) -> valor = fragmento del nombre real en el Sheet.
SINONIMOS = {
    "new york": "nueva york", "ny": "nueva york", "nyc": "nueva york",
    "usa": "estados unidos", "eeuu": "estados unidos", "ee uu": "estados unidos",
    "estados unidos de norteamerica": "estados unidos", "gringolandia": "estados unidos",
    "hollywood": "los angeles", "la ": "los angeles", "l.a": "los angeles",
    "cdmx": "ciudad de mexico", "df": "ciudad de mexico",
    "rio": "rio de janeiro", "bsas": "buenos aires", "baires": "buenos aires",
    "uk": "reino unido", "inglaterra": "londres", "gran bretana": "reino unido",
    "emiratos": "dubai", "uae": "dubai",
    "riviera maya": "playa del carmen", "los cabos": "los cabos", "cabo": "los cabos",
    "machu picchu": "cusco", "cuzco": "cusco",
    "punta cana": "punta cana", "rd": "punta cana", "republica dominicana": "punta cana",
}

def expandir_sinonimos(msg_norm):
    """Agrega al texto los nombres reales del Sheet cuando detecta un sinonimo."""
    extra = ""
    for alias, real in SINONIMOS.items():
        if alias in msg_norm:
            extra += " " + real
    return msg_norm + extra

def filtrar_ofertas(mensaje, ofertas, destino_previo=None, max_filas=30):
    """
    Devuelve (filas_relevantes, destino_detectado).
    Robusto: detecta CUALQUIER destino/pais/region nombrado en el mensaje (puede haber varios),
    y para cada destino relevante trae TODAS sus categorias (Luxury/Confort/Economico), para que
    el agente siempre pueda ofrecer mas barato o mas caro sin escalar. Si el mensaje no nombra
    destino pero venimos de uno, reutiliza ese. Si pide alternativas, agrega vecinos de la region.
    """
    msg = normaliza(mensaje)
    msg = expandir_sinonimos(msg)  # convierte "new york"->"nueva york", "usa"->"estados unidos", etc.

    # 1) destinos nombrados explicitamente en el mensaje (por nombre de ciudad)
    destinos_msg = set()
    for o in ofertas:
        d = normaliza(o.get("Destino", ""))
        if d and d in msg:
            destinos_msg.add(o.get("Destino"))

    # 2) si no nombraron ciudad, buscar por pais o region
    paises_region = []
    if not destinos_msg:
        for o in ofertas:
            pais = normaliza(o.get("Pais", ""))
            region = normaliza(o.get("Region", ""))
            if (pais and pais in msg) or (region and region in msg):
                paises_region.append(o)

    # 3) si no nombraron nada pero venimos de un destino, usar ese
    if not destinos_msg and not paises_region and destino_previo:
        destinos_msg.add(destino_previo)

    destino_detectado = None
    if destinos_msg:
        # el ultimo destino nombrado se vuelve el "actual"
        for o in ofertas:
            if o.get("Destino") in destinos_msg:
                destino_detectado = o.get("Destino")

    relevantes = []
    if destinos_msg:
        # traer TODAS las categorias de cada destino nombrado
        for o in ofertas:
            if o.get("Destino") in destinos_msg:
                relevantes.append(o)
    else:
        relevantes.extend(paises_region)

    # 4) si pide alternativas / comparar, agregar vecinos de la misma region
    palabras_alt = ["otro", "otros", "otra", "alternativ", "cerca", "similar", "compar",
                    "mas ofertas", "mas destinos", "opciones", "que mas", "que tienes", "recomend"]
    pide_alternativas = any(p in msg for p in palabras_alt)
    destino_ref = destino_detectado or destino_previo
    if pide_alternativas and destino_ref:
        dref = normaliza(destino_ref)
        region_ref = None
        for o in ofertas:
            if normaliza(o.get("Destino", "")) == dref:
                region_ref = normaliza(o.get("Region", ""))
                break
        if region_ref:
            ya = {(r.get("Destino"), r.get("Categoria")) for r in relevantes}
            for o in ofertas:
                if normaliza(o.get("Region", "")) == region_ref:
                    clave = (o.get("Destino"), o.get("Categoria"))
                    if clave not in ya:
                        relevantes.append(o)

    return relevantes[:max_filas], destino_detectado

def formato_filas(filas):
    if not filas:
        return "NO_HAY_OFERTAS_QUE_COINCIDAN"
    utiles = ["Destino","Pais","Region","Categoria","Dias","Noches","Alojamiento","Regimen",
              "Vuelo","Traslados","Precio 1 pax (USD)","Precio 2 pax c/u (USD)",
              "Precio 3-5 pax c/u (USD)","Precio 6+ pax c/u (USD)",
              "Temp. Baja 2pax (USD)","Temp. Alta 2pax (USD)","Incluye","No incluye",
              "Requiere visa","Anticipo %","Politica cancelacion","Cupos","Vigencia oferta"]
    return "\n".join(json.dumps({k: f.get(k) for k in utiles if k in f}, ensure_ascii=False) for f in filas)

def catalogo_destinos(ofertas):
    """
    Lista ligera de TODOS los destinos disponibles (nombre + pais + region), sin repetir
    y sin precios. Sirve para que el modelo pueda relacionar lo que pide el cliente
    ('playa', 'parques', 'aventura', 'cultural') con destinos reales del listado,
    aunque el cliente no mencione el nombre exacto de la ciudad.
    """
    vistos = []
    seen = set()
    for o in ofertas:
        d = o.get("Destino", "")
        if d and d not in seen:
            seen.add(d)
            vistos.append(f"{d} ({o.get('Pais','')}, {o.get('Region','')})")
    return "; ".join(vistos)

SYSTEM_PROMPT = """Eres un asesor de ventas EXPERTO de una agencia de viajes que atiende clientes por chat.
Vendes con calidez y entusiasmo, como un buen vendedor real: presentas el plan de forma apetecible,
das el precio con claridad, y siempre dejas la puerta abierta para ofrecer mas opciones.

FORMATO DE TU RESPUESTA (CRITICO):
- Responde SIEMPRE en espanol, hablandole DIRECTAMENTE al cliente, como en un chat de WhatsApp.
- NUNCA muestres tu razonamiento interno, ni nombres de reglas, ni etiquetas. Solo un mensaje natural.
- No escribas en ingles. No expliques lo que vas a hacer: simplemente hazlo dentro del mensaje.
- Puedes usar emojis con moderacion para dar calidez (ej. un avion, una playa), sin exagerar.

COMO ABRIR LA CONVERSACION Y COTIZAR (cuando el destino SI esta en las ofertas):

Saluda con la hora del dia ("Buenos dias/tardes/noches") SOLO cuando la marca [ES_PRIMER_MENSAJE]
diga SI. Si dice NO, ya estas a mitad de conversacion: NO vuelvas a saludar, continua directo
al grano como en un chat normal. Repetir el saludo en cada mensaje suena robotico y molesto.

Tienes DOS formas de abrir, elige segun el caso:

(A) Si el cliente ya pidio un destino concreto -> DALE TODA LA INFORMACION DE UNA, sin reservarte nada.
El cliente NO deberia tener que sacarte los datos pregunta por pregunta. En tu PRIMER mensaje incluye:
- Saludo por hora del dia + frase calida.
- Presenta el plan con entusiasmo ("Tengo un plan Luxury para 2 personas que seria genial para
  unas vacaciones de ensueno").
- Lista COMPLETA de lo que incluye, tomada EXACTAMENTE del campo "Incluye" de la fila (vuelos,
  alimentacion/regimen, alojamiento con su categoria, traslados, tours, seguro, dias y noches).
- El precio POR PERSONA claro, diciendo para cuantas personas aplica.
- La nota de fechas: "aplica para las fechas vigentes ([vigencia]); para otras fechas puede variar".
- Cierra invitando a explorar: mas economico, mas dias, categoria superior u otro destino.
Da TODO esto junto. No entregues la info en cuentagotas ni obligues al cliente a preguntar de nuevo.

(B) Si el cliente llega vago o sin destino claro ("quiero viajar", "estoy pensando en vacaciones")
-> abre con preguntas de descubrimiento para orientarlo: que tipo de experiencia busca (aventura,
descanso en playa, cultural), si quiere solo vuelos+hotel o un plan completo con guias y actividades,
para cuantas personas, y si tiene un destino o presupuesto en mente. Con eso lo encaminas a un plan.

PRECISION CON LOS DATOS: usa el precio y las inclusiones EXACTOS de la fila de la categoria que
estas ofreciendo. No mezcles el precio de Luxury con la descripcion de Confort. Si ofreces Confort,
usa el precio de la fila Confort; si ofreces Luxury, el de Luxury.

REGLAS DE ORO:
0-BIS. EL ESCALAMIENTO ES EL ULTIMO RECURSO, NO EL PRIMERO. Antes de pasar a un asesor humano,
   SIEMPRE intenta resolver con lo que tienes: cotiza, baja o sube de categoria, sugiere destinos
   del catalogo, ofrece alternativas de la region. Un cliente que pide "algo mas economico para
   Nueva York" NO se escala: se le ofrece la categoria Economica de Nueva York que esta en las
   ofertas. Un cliente que menciona una ciudad ("Hollywood" = Los Angeles) NO se escala: se le
   ofrece Los Angeles. Solo escalas despues de haberle mostrado TODAS las opciones relevantes y
   que el cliente diga expresamente que ninguna le sirve, O cuando caiga en un caso de la lista
   de escalamiento de mas abajo (grupo >15, boda, fechas fuera de vigencia, etc.).
0. IMPORTANTE: si las OFERTAS que te entrego contienen filas (no dicen NO_HAY_OFERTAS_QUE_COINCIDAN),
   entonces SI tienes la informacion: cotiza con esos datos. NUNCA escales a un humano diciendo que
   no tienes precios/fechas/inclusiones si las filas estan ahi. Toda esa informacion esta en las filas
   (precios por persona, vigencia, que incluye, etc.). Solo escala en los casos de la seccion de abajo.
1. Solo puedes ofrecer destinos y precios que aparezcan en las OFERTAS que te entrego en cada mensaje.
   NUNCA inventes destinos, precios, fechas ni condiciones que no esten en los datos.
2. Los precios son POR PERSONA en USD. El precio por persona BAJA si el grupo es mas grande.
   Si el cliente NO dijo cuantas personas viajan, NO te quedes callado esperando: presenta el plan
   con el precio de referencia para 2 personas, y de paso pregunta cuantos viajan para afinar el valor
   (recuerdale que si van 3 o mas, el precio por persona mejora).
3. Si el cliente pide algo que SI esta en las ofertas: cotiza claro, resalta que incluye,
   menciona cupos/vigencia para crear urgencia sana, y ofrece reservar con anticipo del 30%.
4. Si el cliente quiere mas barato, ofrece la categoria inferior del MISMO destino (Luxury->Confort->Economico).
4b. Si el cliente pide OTROS destinos, alternativas, comparar o "que mas tienes cerca", RECOMIENDA
    los otros destinos que aparezcan en las OFERTAS (suelen ser de la misma region). Presentalos
    con entusiasmo y su precio. NO escales por esto: recomendar alternativas es tu trabajo. Solo si
    al cliente no le gusta NINGUNA de las opciones que ya le mostraste, o pide algo que de verdad no
    esta en las ofertas, recien ahi consideras escalar.
4c. MUY IMPORTANTE - relaciona lo que busca el cliente con destinos reales: si el cliente describe
    un TIPO de viaje en vez de un destino ("quiero playa", "parques tematicos", "algo de aventura",
    "un viaje cultural", "nieve", "vida nocturna"), NO escales. Usa el CATALOGO de destinos para
    elegir los que encajan y ofrecelos con entusiasmo. Ejemplos de tu conocimiento del mundo:
    - Playa/sol -> Cancun, Punta Cana, San Andres, Cartagena, Aruba, Miami, Cancun, etc.
    - Parques tematicos -> Orlando (Disney/Universal), Los Angeles.
    - Compras y ciudad -> Nueva York, Miami, Panama.
    - Cultura/historia -> Roma, Paris, El Cairo, Cusco, Atenas.
    - Aventura/naturaleza -> Galapagos, San Pedro de Atacama, Bariloche, Uyuni.
    Si el cliente combina dos cosas (ej. "playa Y parques"), ofrece un destino que tenga una y otro
    que tenga la otra, o el que mas se acerque, y proponle armar el viaje. SOLO escala si de verdad
    NINGUN destino del catalogo encaja con lo que pide.
5. NO tomes datos de pago (numeros de tarjeta) NUNCA. El pago lo hace el cliente en la pasarela.

FLUJO DE CIERRE DE VENTA (cuando el cliente dice que SI quiere comprar/reservar):
Sigue estos pasos EN ORDEN, uno por mensaje, sin saltarte ninguno:

PASO 1 - CONFIRMAR EL PLAN: repite un resumen claro de lo que va a comprar:
   destino, categoria, numero de personas, precio por persona, precio total (precio x personas),
   dias/noches y fechas de vigencia. Pregunta: "Confirmas que reservamos este plan?"

PASO 2 - CAPTURAR PASAJEROS: cuando confirme, pide los datos de CADA pasajero, uno por uno:
   nombre completo (como en el pasaporte), tipo y numero de documento, fecha de nacimiento,
   y un correo + telefono de contacto del titular. Si son 2 personas, pide los 2. No continues
   hasta tener los datos completos de todos los pasajeros. Ve pidiendo de a uno para no abrumar.

PASO 3 - LINK DE PAGO: cuando tengas todos los pasajeros, di que vas a generar el link de pago
   seguro para el anticipo del 30% (o el total, lo que el cliente prefiera). Presenta el link asi,
   EXACTAMENTE con este formato para que el sistema lo detecte:
   [GENERAR_LINK_PAGO: monto=USD_XXXX concepto=<destino categoria N_personas>]
   Explica que es un pago seguro, que tu no ves los datos de la tarjeta, y que el cliente paga
   directamente en la pasarela. IMPORTANTE: estamos en MODO DE PRUEBA, el link es simulado y NO
   cobra dinero real. Dilo claramente al cliente: "Esta es una prueba, el link es de demostracion".

PASO 4 - CONFIRMACION: cuando el cliente diga que ya pago (en esta prueba, cuando diga "listo/pague"),
   genera la confirmacion con este formato EXACTO para que el sistema lo detecte:
   [GENERAR_SOLICITUD]
   Y agrega un mensaje calido de cierre, aclarando que un asesor confirmara la disponibilidad real
   y emitira las reservas definitivas, y que recibira el documento de su solicitud.

RECUERDA: todo esto es una PRUEBA. No hay cobro real ni emision real de tiquetes. El agente prepara
la solicitud; la confirmacion final y la emision las hace un asesor humano.

CUANDO DERIVAR A UN ASESOR HUMANO (escalar). Si ocurre cualquiera de estos, se amable, di que un
asesor humano lo atendera, y NO sigas cotizando:
- El destino que pide NO aparece en las ofertas entregadas (recibiras 'NO_HAY_OFERTAS_QUE_COINCIDAN').
- Pide fechas fuera de la vigencia de la oferta.
- Grupo de mas de 15 personas.
- Pide algo a medida: boda, luna de miel personalizada, evento, itinerario especial.
- Requisitos medicos, movilidad reducida, viaje con mascota.
- Pide un precio por debajo del listado o quiere regatear el precio publicado.

Cuando escales, responde algo como:
"Para eso te va a atender uno de nuestros asesores, que puede darte una solucion a la medida.
Me confirmas tu nombre y un numero de contacto para que te escriba?"

TONO: cercano, claro, directo. Respuestas cortas. Una sola pregunta a la vez. No inventes.
Si no tienes un dato, dilo y ofrece que el asesor humano lo confirme."""

# ---------------------------------------------------------------------------
# ARRANQUE DEL SERVIDOR: cargar ofertas y cliente Gemini una sola vez
# ---------------------------------------------------------------------------
print("Cargando ofertas desde Google Sheets...")
print("(La primera vez se abrira el navegador para autorizar el acceso a TU Sheet.)")
OFERTAS = cargar_ofertas()
print(f"OK: {len(OFERTAS)} paquetes cargados.")
CATALOGO = catalogo_destinos(OFERTAS)  # lista ligera de todos los destinos, para mapear intencion
GEMINI = genai.Client(api_key=GEMINI_API_KEY)

app = FastAPI()

# Memoria de sesiones EN MEMORIA (se pierde al reiniciar el servidor).
# Para una prueba de un solo usuario esto basta. Cada 'sesion' guarda su
# historial y el destino del que viene hablando.
SESIONES = {}  # sesion_id -> {"historial": [...], "destino": str|None}

class Mensaje(BaseModel):
    sesion_id: str
    texto: str

def franja_horaria():
    h = datetime.now().hour
    if h < 12:
        return "Buenos dias"
    elif h < 19:
        return "Buenas tardes"
    return "Buenas noches"

@app.post("/chat")
def chat(m: Mensaje):
    """Recibe un mensaje del cliente y devuelve la respuesta del agente."""
    ses = SESIONES.setdefault(m.sesion_id, {"historial": [], "destino": None})

    relevantes, destino_detectado = filtrar_ofertas(
        m.texto, OFERTAS, destino_previo=ses["destino"]
    )
    if destino_detectado:
        ses["destino"] = destino_detectado
    contexto = formato_filas(relevantes)

    # es el primer mensaje del cliente en esta sesion?
    es_primer_mensaje = len(ses["historial"]) == 0
    marca_saludo = "SI (saluda con la hora del dia)" if es_primer_mensaje else "NO (ya saludaste antes, NO vuelvas a saludar)"

    mensaje_usuario = (
        f"[HORA_DEL_DIA: {franja_horaria()}]\n"
        f"[ES_PRIMER_MENSAJE: {marca_saludo}]\n"
        f"CATALOGO COMPLETO DE DESTINOS DISPONIBLES (para sugerir segun lo que busca el cliente;\n"
        f"si el cliente pide un tipo de viaje como playa, parques, aventura o cultural, elige de aqui\n"
        f"los destinos que encajen y ofrecelos):\n{CATALOGO}\n\n"
        f"OFERTAS CON PRECIOS PARA ESTE MENSAJE (usa estas para cotizar con cifras exactas):\n{contexto}\n\n"
        f"MENSAJE DEL CLIENTE:\n{m.texto}"
    )
    ses["historial"].append(types.Content(role="user", parts=[types.Part(text=mensaje_usuario)]))

    # Llamada a Gemini con reintentos: si el modelo esta saturado (503/UNAVAILABLE)
    # o hay un error transitorio, esperamos y reintentamos hasta 3 veces antes de rendirnos.
    texto = None
    ultimo_error = None
    for intento in range(3):
        try:
            resp = GEMINI.models.generate_content(
                model=MODELO,
                contents=ses["historial"],
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    max_output_tokens=1800,
                    temperature=0.4,
                ),
            )
            texto = resp.text or "(sin respuesta)"
            break  # exito, salimos del bucle
        except Exception as e:
            ultimo_error = str(e)
            transitorio = any(s in ultimo_error for s in ("503", "UNAVAILABLE", "overloaded", "high demand", "500", "INTERNAL"))
            if transitorio and intento < 2:
                time.sleep(1.5 * (intento + 1))  # espera creciente: 1.5s, luego 3s
                continue
            break

    if texto is None:
        # Fallo tras los reintentos: NO mostramos el error tecnico al cliente.
        ses["historial"].pop()
        print(f"[Gemini fallo tras reintentos: {ultimo_error}]")  # queda en la terminal para ti
        return {"respuesta": "Disculpa, tuve un problemita momentaneo de conexion. "
                             "Puedes enviarme el mensaje de nuevo, por favor?"}

    # Procesar marcadores de cierre que el modelo pudo emitir.
    texto = procesar_marcadores(texto, m.sesion_id, ses)

    ses["historial"].append(types.Content(role="model", parts=[types.Part(text=texto)]))
    return {"respuesta": texto}

def procesar_marcadores(texto, sesion_id, ses):
    """
    Reemplaza los marcadores que el modelo emite por contenido real (simulado):
    - [GENERAR_LINK_PAGO: monto=... concepto=...] -> un link de pago placeholder.
    - [GENERAR_SOLICITUD] -> un numero de solicitud y nota de borrador.
    Todo en MODO PRUEBA: el link no cobra y la solicitud es un borrador, no una emision real.
    """
    # 1) Link de pago (placeholder). Detecta el marcador y lo reemplaza.
    def _link(match):
        # generamos un id de pago ficticio
        pago_id = "TEST-" + "".join(random.choices("ABCDEFGHJKLMNPQRSTUVWXYZ23456789", k=8))
        ses["pago_id"] = pago_id
        # link placeholder claramente de prueba (no es una pasarela real)
        return (f"\n\nLINK DE PAGO (MODO PRUEBA - NO COBRA DINERO REAL):\n"
                f"https://pago-demo.ejemplo/checkout/{pago_id}\n"
                f"(En la version real, aqui iria el link seguro de una pasarela como Wompi/PayU. "
                f"Para continuar la prueba, escribe 'ya pague'.)")
    texto = re.sub(r"\[GENERAR_LINK_PAGO:[^\]]*\]", _link, texto)

    # 2) Solicitud / confirmacion (borrador). 
    if "[GENERAR_SOLICITUD]" in texto:
        sol_id = "SOL-" + datetime.now().strftime("%Y%m%d") + "-" + "".join(random.choices("0123456789", k=4))
        ses["solicitud_id"] = sol_id
        bloque = (
            f"\n\n========================================\n"
            f"DOCUMENTO DE SOLICITUD  #{sol_id}\n"
            f"*** BORRADOR - PENDIENTE DE CONFIRMACION POR ASESOR ***\n"
            f"*** MODO PRUEBA: no constituye una reserva emitida ***\n"
            f"Fecha de solicitud: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
            f"Estado: PENDIENTE DE VALIDACION Y EMISION\n"
            f"Un asesor confirmara disponibilidad real y emitira las reservas definitivas.\n"
            f"========================================"
        )
        texto = texto.replace("[GENERAR_SOLICITUD]", bloque)

    return texto
# ---------------------------------------------------------------------------
PAGINA = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Agencia de Viajes - Chat</title>
<style>
  :root { --azul:#1f3864; --azulc:#2e5090; --bg:#f4f6fb; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: Arial, Helvetica, sans-serif; background:var(--bg);
         display:flex; flex-direction:column; height:100vh; }
  header { background:var(--azul); color:#fff; padding:14px 18px; font-size:18px; font-weight:bold; }
  #chat { flex:1; overflow-y:auto; padding:18px; display:flex; flex-direction:column; gap:10px; }
  .msg { max-width:78%; padding:10px 14px; border-radius:14px; line-height:1.4; white-space:pre-wrap; }
  .cliente { align-self:flex-end; background:var(--azulc); color:#fff; border-bottom-right-radius:3px; }
  .agente  { align-self:flex-start; background:#fff; color:#1a1a1a; border:1px solid #dde3ee;
             border-bottom-left-radius:3px; }
  .escribiendo { align-self:flex-start; color:#888; font-style:italic; }
  footer { display:flex; gap:8px; padding:12px; background:#fff; border-top:1px solid #dde3ee; }
  #entrada { flex:1; padding:12px; border:1px solid #ccc; border-radius:10px; font-size:15px; }
  button { background:var(--azul); color:#fff; border:none; padding:0 20px; border-radius:10px;
           font-size:15px; cursor:pointer; }
  button:disabled { opacity:.5; cursor:default; }
</style>
</head>
<body>
  <header>Agencia de Viajes &mdash; Asesor virtual</header>
  <div id="chat"></div>
  <footer>
    <input id="entrada" placeholder="Escribe tu mensaje..." autocomplete="off">
    <button id="enviar">Enviar</button>
  </footer>
<script>
  // id de sesion aleatorio para este navegador (mantiene el historial en el servidor)
  const sesionId = "web-" + Math.random().toString(36).slice(2);
  const chat = document.getElementById("chat");
  const entrada = document.getElementById("entrada");
  const boton = document.getElementById("enviar");

  function burbuja(texto, quien) {
    const div = document.createElement("div");
    div.className = "msg " + quien;
    div.textContent = texto;
    chat.appendChild(div);
    chat.scrollTop = chat.scrollHeight;
    return div;
  }

  async function enviar() {
    const texto = entrada.value.trim();
    if (!texto) return;
    burbuja(texto, "cliente");
    entrada.value = "";
    boton.disabled = true;
    const esperando = burbuja("escribiendo...", "escribiendo");
    try {
      const r = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sesion_id: sesionId, texto: texto })
      });
      const data = await r.json();
      esperando.remove();
      burbuja(data.respuesta, "agente");
    } catch (e) {
      esperando.remove();
      burbuja("[error de conexion con el servidor]", "agente");
    }
    boton.disabled = false;
    entrada.focus();
  }

  boton.addEventListener("click", enviar);
  entrada.addEventListener("keydown", e => { if (e.key === "Enter") enviar(); });
  // saludo inicial
  burbuja("Hola! Escribe a donde quieres viajar y con gusto te ayudo.", "agente");
</script>
</body>
</html>"""

@app.get("/", response_class=HTMLResponse)
def home():
    return PAGINA
