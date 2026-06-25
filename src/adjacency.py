"""Adjacency helpers for Ukrainian oblasts used in geography features."""

from __future__ import annotations


DIRECT_NEIGHBORS: dict[str, set[str]] = {
    "Cherkaska oblast": {
        "Kyivska oblast",
        "Kirovohradska oblast",
        "Poltavska oblast",
        "Vinnytska oblast",
    },
    "Chernihivska oblast": {
        "Kyivska oblast",
        "Poltavska oblast",
        "Sumska oblast",
    },
    "Chernivetska oblast": {
        "Ivano-Frankivska oblast",
        "Khmelnytska oblast",
        "Ternopilska oblast",
        "Vinnytska oblast",
    },
    "Dnipropetrovska oblast": {
        "Donetska oblast",
        "Kharkivska oblast",
        "Khersonska oblast",
        "Kirovohradska oblast",
        "Mykolaivska oblast",
        "Poltavska oblast",
        "Zaporizka oblast",
    },
    "Donetska oblast": {
        "Dnipropetrovska oblast",
        "Kharkivska oblast",
        "Luhanska oblast",
        "Zaporizka oblast",
    },
    "Ivano-Frankivska oblast": {
        "Chernivetska oblast",
        "Lvivska oblast",
        "Ternopilska oblast",
        "Zakarpatska oblast",
    },
    "Kharkivska oblast": {
        "Dnipropetrovska oblast",
        "Donetska oblast",
        "Luhanska oblast",
        "Poltavska oblast",
        "Sumska oblast",
    },
    "Khersonska oblast": {
        "Dnipropetrovska oblast",
        "Mykolaivska oblast",
        "Zaporizka oblast",
    },
    "Khmelnytska oblast": {
        "Chernivetska oblast",
        "Rivnenska oblast",
        "Ternopilska oblast",
        "Vinnytska oblast",
        "Zhytomyrska oblast",
    },
    "Kirovohradska oblast": {
        "Cherkaska oblast",
        "Dnipropetrovska oblast",
        "Mykolaivska oblast",
        "Odeska oblast",
        "Poltavska oblast",
        "Vinnytska oblast",
    },
    "Kyivska oblast": {
        "Cherkaska oblast",
        "Chernihivska oblast",
        "Kyiv City",
        "Poltavska oblast",
        "Vinnytska oblast",
        "Zhytomyrska oblast",
    },
    "Kyiv City": {
        "Kyivska oblast",
    },
    "Luhanska oblast": {
        "Donetska oblast",
        "Kharkivska oblast",
    },
    "Lvivska oblast": {
        "Ivano-Frankivska oblast",
        "Rivnenska oblast",
        "Ternopilska oblast",
        "Volynska oblast",
        "Zakarpatska oblast",
    },
    "Mykolaivska oblast": {
        "Dnipropetrovska oblast",
        "Khersonska oblast",
        "Kirovohradska oblast",
        "Odeska oblast",
    },
    "Odeska oblast": {
        "Kirovohradska oblast",
        "Mykolaivska oblast",
        "Vinnytska oblast",
    },
    "Poltavska oblast": {
        "Cherkaska oblast",
        "Chernihivska oblast",
        "Dnipropetrovska oblast",
        "Kharkivska oblast",
        "Kirovohradska oblast",
        "Kyivska oblast",
        "Sumska oblast",
    },
    "Rivnenska oblast": {
        "Khmelnytska oblast",
        "Lvivska oblast",
        "Ternopilska oblast",
        "Volynska oblast",
        "Zhytomyrska oblast",
    },
    "Sumska oblast": {
        "Chernihivska oblast",
        "Kharkivska oblast",
        "Poltavska oblast",
    },
    "Ternopilska oblast": {
        "Chernivetska oblast",
        "Ivano-Frankivska oblast",
        "Khmelnytska oblast",
        "Lvivska oblast",
        "Rivnenska oblast",
    },
    "Vinnytska oblast": {
        "Cherkaska oblast",
        "Chernivetska oblast",
        "Khmelnytska oblast",
        "Kirovohradska oblast",
        "Kyivska oblast",
        "Odeska oblast",
        "Zhytomyrska oblast",
    },
    "Volynska oblast": {
        "Lvivska oblast",
        "Rivnenska oblast",
    },
    "Zakarpatska oblast": {
        "Ivano-Frankivska oblast",
        "Lvivska oblast",
    },
    "Zaporizka oblast": {
        "Dnipropetrovska oblast",
        "Donetska oblast",
        "Khersonska oblast",
    },
    "Zhytomyrska oblast": {
        "Khmelnytska oblast",
        "Kyivska oblast",
        "Rivnenska oblast",
        "Vinnytska oblast",
    },
}


def derive_second_ring_neighbors(direct_neighbors: dict[str, set[str]]) -> dict[str, set[str]]:
    """Return neighbors-of-neighbors excluding the oblast and direct neighbors."""
    second_ring: dict[str, set[str]] = {}
    for oblast, first_ring in direct_neighbors.items():
        ring_two: set[str] = set()
        for neighbor in first_ring:
            ring_two.update(direct_neighbors.get(neighbor, set()))
        ring_two.discard(oblast)
        ring_two.difference_update(first_ring)
        second_ring[oblast] = ring_two
    return second_ring


SECOND_RING_NEIGHBORS = derive_second_ring_neighbors(DIRECT_NEIGHBORS)


def validate_adjacency(direct_neighbors: dict[str, set[str]]) -> list[str]:
    """Return human-readable validation errors for the direct adjacency map."""
    errors: list[str] = []
    for oblast, neighbors in direct_neighbors.items():
        if oblast in neighbors:
            errors.append(f"{oblast} lists itself as a direct neighbor")
        for neighbor in neighbors:
            if neighbor not in direct_neighbors:
                errors.append(f"{oblast} references unknown neighbor {neighbor}")
                continue
            if oblast not in direct_neighbors[neighbor]:
                errors.append(f"{oblast} -> {neighbor} is not symmetric")
    for oblast, second_ring in derive_second_ring_neighbors(direct_neighbors).items():
        if oblast in second_ring:
            errors.append(f"{oblast} appears in its own second ring")
        overlap = second_ring.intersection(direct_neighbors[oblast])
        if overlap:
            errors.append(f"{oblast} second ring overlaps direct neighbors: {sorted(overlap)}")
    return errors
