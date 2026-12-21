"""Fictional investor personas used only by the classroom demo mode."""


PRESET_PROFILES = {
    "student": {
        "name": "學生（Student）",
        "description": "虛構學生：資金有限、投資經驗較少，以長期累積資產及學習投資為目標。",
        "full_name": "陳小宇",
        "age": 22,
        "identity": "大學四年級學生",
        "occupation": "兼職工作",
        "income_source": "兼職及家庭支持",
        "investment_experience": "1 年以下",
        "investment_goal": "長期資產累積",
        "investment_style": "穩健成長型",
        "monthly_income": 18000,
        "monthly_expenses": 13000,
        "monthly_savings": 5000,
        "cash_savings": 120000,
        "planned_investment": 30000,
        "reserve_months": 6,
        "investment_horizon": "10 年以上",
        "risk_willingness": 45,
        "liquidity_need": "高",
        "background": (
            "即將畢業的大學生，目前主要透過兼職工作累積儲蓄。"
            "希望透過長期投資建立資產，但投資經驗較少，且目前可投入資金有限。"
        ),
        "answers": {
            "Q1": "B", "Q2": "C", "Q3": "D", "Q4": "B", "Q5": "B",
            "Q6": "A", "Q7": "B", "Q8": "C", "Q9": "C", "Q10": "B",
            "Q11": "A", "Q12": "B", "Q13": "B", "Q14": "B", "Q15": "B",
            "Q16": "A", "Q17": "B", "Q18": "C", "Q19": "E", "Q20": "B",
        },
    },
    "employee": {
        "name": "上班族（Professional）",
        "description": "虛構科技業工程師：固定薪資、具基本投資經驗，為資產成長及購屋做準備。",
        "full_name": "林志豪",
        "age": 35,
        "identity": "科技業工程師",
        "occupation": "科技業工程師",
        "income_source": "固定薪資",
        "investment_experience": "3 至 5 年",
        "investment_goal": "財富成長與購屋準備",
        "investment_style": "積極成長型",
        "monthly_income": 75000,
        "monthly_expenses": 42000,
        "monthly_savings": 33000,
        "cash_savings": 900000,
        "planned_investment": 400000,
        "reserve_months": 6,
        "investment_horizon": "5–10 年",
        "risk_willingness": 70,
        "liquidity_need": "中",
        "background": (
            "具有固定薪資的科技業工程師，已累積一定儲蓄。"
            "希望透過投資增加資產，並為未來購屋準備資金。"
            "具備基本投資知識，願意承擔較高市場波動。"
        ),
        "answers": {
            "Q1": "C", "Q2": "C", "Q3": "C", "Q4": "C", "Q5": "B",
            "Q6": "C", "Q7": "C", "Q8": "D", "Q9": "C", "Q10": "C",
            "Q11": "B", "Q12": "C", "Q13": "C", "Q14": "C", "Q15": "B",
            "Q16": "B", "Q17": "D", "Q18": "D", "Q19": "D", "Q20": "B",
        },
    },
    "retiree": {
        "name": "準退休族（Pre-retiree）",
        "description": "虛構準退休主管：投資經驗豐富，更重視退休準備、資產保全及流動性。",
        "full_name": "王美玲",
        "age": 58,
        "identity": "企業行政主管",
        "occupation": "企業行政主管",
        "income_source": "固定薪資",
        "investment_experience": "10 年以上",
        "investment_goal": "退休準備與資產保全",
        "investment_style": "保守穩健型",
        "monthly_income": 95000,
        "monthly_expenses": 62000,
        "monthly_savings": 33000,
        "cash_savings": 2400000,
        "planned_investment": 1200000,
        "reserve_months": 12,
        "investment_horizon": "3–5 年",
        "risk_willingness": 30,
        "liquidity_need": "高",
        "background": (
            "即將退休的企業主管，已累積一定資產。"
            "具有豐富投資經驗，但更重視資產保全與資金流動性。"
            "希望降低市場波動對退休準備金的影響。"
        ),
        "answers": {
            "Q1": "B", "Q2": "B", "Q3": "B", "Q4": "B", "Q5": "B",
            "Q6": "C", "Q7": "C", "Q8": "D", "Q9": "D", "Q10": "C",
            "Q11": "A", "Q12": "C", "Q13": "B", "Q14": "C", "Q15": "C",
            "Q16": "A", "Q17": "D", "Q18": "B", "Q19": "D", "Q20": "A",
        },
    },
}


def calculate_demo_investable_capital(profile):
    """Cap a demo investment at both the planned amount and cash after reserve."""
    emergency_reserve = profile["monthly_expenses"] * profile["reserve_months"]
    available_after_reserve = profile["cash_savings"] - emergency_reserve
    return max(0, min(profile["planned_investment"], available_after_reserve))
