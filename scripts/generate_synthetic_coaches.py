import argparse
import random
from pathlib import Path

import pandas as pd


FIRST_NAMES = [
    "Aisha",
    "Rahul",
    "Mei",
    "Diego",
    "Fatima",
    "Kenji",
    "Sofia",
    "Noah",
    "Grace",
    "Nadia",
    "Victor",
    "Emily",
    "James",
    "Laura",
    "Helena",
    "Samir",
    "Hassan",
    "Olivia",
    "Arjun",
    "Priya",
]

LAST_NAMES = [
    "Khan",
    "Mehta",
    "Lin",
    "Martinez",
    "El-Sayed",
    "Tanaka",
    "Rossi",
    "Williams",
    "Kim",
    "Hassan",
    "Nguyen",
    "Johnson",
    "Chen",
    "Garcia",
    "Svensson",
    "Patel",
    "Ali",
    "Brown",
    "Singh",
    "Sharma",
]

EXPERTISE = [
    "Leadership",
    "Executive presence",
    "Stakeholder management",
    "Strategic thinking",
    "OKRs",
    "Product leadership",
    "People management",
    "Conflict resolution",
    "Career growth",
    "Communication",
    "Negotiation",
    "Change management",
    "Agile leadership",
    "Decision making",
    "Time management",
    "Burnout recovery",
    "Team building",
    "Feedback coaching",
    "Interview coaching",
    "Org design",
]

STYLES = [
    "Structured",
    "Socratic",
    "Empathetic",
    "Supportive",
    "Direct",
    "Challenging",
    "Action-oriented",
    "Reflective",
    "Accountability",
]

INDUSTRIES = [
    "Fintech",
    "Banking",
    "Payments",
    "SaaS",
    "E-commerce",
    "Healthcare",
    "Biotech",
    "Pharma",
    "Enterprise software",
    "Cloud",
    "Retail",
    "Consumer tech",
    "Manufacturing",
    "Public sector",
    "Education",
    "Media",
    "Telecom",
    "Insurance",
    "Startups",
    "Consulting",
]

CERTS = [
    "ICF-ACC",
    "ICF-PCC",
    "ICF-MCC",
    "ICAgile",
    "OKR-Professional",
    "Certified Sales Leader",
]

LANGUAGES = [
    "English",
    "Hindi",
    "Spanish",
    "Mandarin",
    "Arabic",
    "Japanese",
    "Korean",
    "German",
    "Italian",
    "Swedish",
    "Vietnamese",
    "Urdu",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000, help="Number of synthetic coaches to generate")
    ap.add_argument("--out", type=str, default="data/coaches_synth_5000.csv", help="Output CSV path")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = ap.parse_args()

    random.seed(args.seed)

    rows = []
    for i in range(args.n):
        coach_id = f"S{i+1:05d}"
        name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"

        expertise = _sample_unique(EXPERTISE, k=random.randint(2, 5))
        styles = _sample_unique(STYLES, k=random.randint(2, 4))
        industries = _sample_unique(INDUSTRIES, k=random.randint(1, 3))
        certs = _sample_unique(CERTS, k=random.choice([0, 0, 1, 1, 2]))
        langs = _sample_unique(LANGUAGES, k=random.choice([1, 1, 1, 2]))

        years = _bounded_int(int(random.gauss(mu=9, sigma=4)), lo=2, hi=25)

        profile_text = _build_profile_text(
            expertise_areas=expertise,
            industries=industries,
            coaching_style=styles,
            years=years,
        )

        rows.append(
            {
                "coach_id": coach_id,
                "name": name,
                "expertise_areas": "|".join(expertise),
                "coaching_style": "|".join(styles),
                "industries_served": "|".join(industries),
                "certifications": "|".join(certs),
                "languages": "|".join(langs),
                "years_of_experience": years,
                "profile_text": profile_text,
            }
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Wrote {args.n} coaches to {out_path}")


def _sample_unique(pool: list[str], k: int) -> list[str]:
    if k <= 0:
        return []
    k = min(k, len(pool))
    return random.sample(pool, k=k)


def _bounded_int(x: int, lo: int, hi: int) -> int:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def _build_profile_text(expertise_areas: list[str], industries: list[str], coaching_style: list[str], years: int) -> str:
    exp = ", ".join(expertise_areas[:4])
    ind = ", ".join(industries)
    style = ", ".join(coaching_style[:3])
    return (
        f"Coach with {years} years of experience. "
        f"Expertise in {exp}. "
        f"Industries: {ind}. "
        f"Coaching style: {style}. "
        f"Focus on measurable growth, communication, and leadership habits."
    )


if __name__ == "__main__":
    main()

