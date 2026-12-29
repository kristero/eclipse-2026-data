"""Adopted orientation, scale and centre of the (corrected) Belbimbre image; everything else imports from here."""
import json, numpy as np
_km=json.load(open("km/km_moon.json"))
try: _F=json.load(open("km/km_final.json"))['orientation']
except Exception: _F=dict(rotation_deg=346.2,scale_factor=0.956,sun_dx=-4.5,sun_dy=3.5)
ROT=_F['rotation_deg']; SCF=_F['scale_factor']; DX=_F['sun_dx']; DY=_F['sun_dy']
MOON_CX,MOON_CY,MOON_R=_km['cx'],_km['cy'],_km['R']
RS0=947.06/_km['scale_arcsec_px']         # solar radius in px if the Moon disc had its true size
RS=RS0*SCF                                # solar radius in px from the coronal structures
CX=MOON_CX+DX; CY=MOON_CY+DY
def solar_to_px(pa_deg,r):
    ph=np.radians(np.asarray(pa_deg)-ROT); return CX-np.asarray(r)*RS*np.sin(ph), CY-np.asarray(r)*RS*np.cos(ph)
