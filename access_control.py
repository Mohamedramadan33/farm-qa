# -*- coding: utf-8 -*-
"""access_control.py — which farms a signed-in reviewer may see.

Reviewers see the farms assigned to them plus any farm they reviewed
themselves (so their own history does not disappear). Admins see everything.
The caller applies this once, where the farm list is built, so the table,
the search, the dropdowns and the review screen all agree.
"""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


def farm_sid(farm: Dict[str, Any], position: int) -> str:
    return str(farm.get("_id", position + 1))


def resolve_assignments(
    farms: Sequence[Dict[str, Any]],
    assignments: Optional[Dict[str, Dict[str, Any]]],
    team_keys: Sequence[str],
) -> Dict[str, str]:
    """submission id -> reviewer key, using the stored assignment or round robin.

    Positions come from the unfiltered list so the fallback stays stable.
    """
    resolved: Dict[str, str] = {}
    if not team_keys:
        return resolved
    for position, farm in enumerate(farms):
        sid = farm_sid(farm, position)
        info = (assignments or {}).get(sid) or {}
        resolved[sid] = info.get("to") or team_keys[position % len(team_keys)]
    return resolved


def reviewed_by_user(record: Any, user_key: str, display_name_of: Callable[[str], str]) -> bool:
    if not isinstance(record, dict):
        return False
    key = str(record.get("Auditor_Key") or "").lower().strip()
    if key:
        return key == user_key
    return str(record.get("Auditor_Name") or "").strip() == display_name_of(user_key)


def visible_farms(
    farms: Sequence[Dict[str, Any]],
    user_key: str,
    is_admin: bool,
    assignments: Optional[Dict[str, Dict[str, Any]]],
    reviews_master: Optional[Dict[str, Any]],
    team_keys: Sequence[str],
    display_name_of: Callable[[str], str],
) -> Tuple[List[Dict[str, Any]], Dict[str, str], Dict[str, str]]:
    """Return (farms this user may see, assignment map, farm id per submission id).

    The two maps cover every farm in the input list, before filtering.
    """
    resolved = resolve_assignments(farms, assignments, team_keys)
    farm_ids = {
        farm_sid(farm, position): str(farm.get("farm_id") or f"FARM-{farm_sid(farm, position)}")
        for position, farm in enumerate(farms)
    }
    if is_admin:
        return list(farms), resolved, farm_ids
    key = (user_key or "").lower().strip()
    master = reviews_master or {}
    visible: List[Dict[str, Any]] = []
    for position, farm in enumerate(farms):
        sid = farm_sid(farm, position)
        fid = str(farm.get("farm_id", f"FARM-{sid}"))
        if resolved.get(sid) == key:
            visible.append(farm)
        elif reviewed_by_user(master.get(fid), key, display_name_of):
            visible.append(farm)
    return visible, resolved, farm_ids
