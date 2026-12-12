"""Detector class name -> inventory label maps.

``None`` keeps the detector's own names (COCO). A map drops every detector
class it does not name, so an open vocabulary is narrowed to the classes a
scene's users care about. Every person-like name must map to ``person``:
that label drives blurring, so a missing synonym is a privacy defect.
"""

from collections.abc import Mapping

PERSON = "person"

# YOLOE prompt-free (yoloe-11*-seg-pf.pt, 4585 names) narrowed to a store.
_STORE_PF: dict[str, str] = {
    **{
        name: PERSON
        for name in (
            "person",
            "man",
            "woman",
            "businessman",
            "business woman",
            "craftsman",
            "fireman",
            "airman",
            "fisherman",
            "tv personality",
            "boy",
            "girl",
            "child",
            "baby",
            "worker",
            "shop assistant",
            "customer",
            "shopper",
            "cashier",
            "pedestrian",
        )
    },
    "shelf": "shelf section",
    "shelve": "shelf section",
    "supermarket shelf": "shelf section",
    "extinguisher": "fire extinguisher",
    "fire extinguisher": "fire extinguisher",
    "shopping cart": "shopping cart",
    "cart": "shopping cart",
    "trolley": "shopping cart",
    "handcart": "shopping cart",
    "shopping basket": "shopping basket",
    "basket": "shopping basket",
    "fridge": "fridge/freezer",
    "refrigerator": "fridge/freezer",
    "freezer": "fridge/freezer",
    "sign": "sign",
    "signage": "sign",
    "warning sign": "sign",
    "doorplate": "sign",
    "label": "label/price tag",
    "price tag": "label/price tag",
    "price label": "label/price tag",
    "exit": "exit",
    "exit sign": "exit",
    "door": "door",
    "glass door": "door",
    "elevator door": "door",
    "doorway": "door",
    "crate": "produce crate",
    "produce": "produce display",
    "fruit": "produce display",
    "vegetable": "produce display",
    "fruit stand": "produce display",
    "beverage": "beverage",
    "bottle": "beverage",
    "glass bottle": "beverage",
    "beer bottle": "beverage",
    "wine bottle": "beverage",
    "milk": "milk and alternatives",
    "chocolate milk": "milk and alternatives",
    "soybean milk": "milk and alternatives",
    "bread": "bakery goods",
    "snack": "packaged food",
    "cereal": "packaged food",
    "package": "packaged goods",
    "carton": "packaged goods",
    "register": "checkout",
    "cash register": "checkout",
}

VOCABULARIES: dict[str, Mapping[str, str] | None] = {
    "coco": None,
    "store": _STORE_PF,
}
