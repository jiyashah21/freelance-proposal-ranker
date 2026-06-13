import os
import random
import csv
import pandas as pd
import numpy as np

# Ensure data directory exists
os.makedirs("data", exist_ok=True)

# Define Indian names and local tech cities
INDIAN_NAMES = [
    "Aarav Patel", "Priya Sharma", "Rohan Gupta", "Ananya Rao", "Arjun Nair", 
    "Diya Malhotra", "Ishan Verma", "Kavya Singh", "Vihaan Reddy", "Sneha Joshi", 
    "Aditya Sen", "Meera Iyer", "Rahul Bose", "Riya Das", "Yash Choudhury", 
    "Sai Krishna", "Dev Mukhopadhyay", "Tanvi Gokhale", "Kabir Mehta", "Neha Deshmukh"
]

CITIES = ["Bengaluru", "Noida", "Gurugram", "Pune", "Mumbai", "Hyderabad", "Chennai", "Delhi"]

CATEGORIES = ["Web Development", "Mobile Apps", "Content Writing", "UI/UX Design", "Data Science"]

# Load real freelancers dataset to seed the training data (User's request to train using real datasets)
real_freelancers_df = pd.read_csv("data/real_freelancers.csv")

REAL_FREELANCERS_BY_CAT = {
    "Web Development": [
        "Karan Goel", "Akshay Saini", "Tanay Pratap", "Shreya Sinha", "Rohan Deshmukh"
    ],
    "Mobile Apps": [
        "Hitesh Choudhary", "Anuj Bhaiya", "Divya Nair", "Vikram Iyer"
    ],
    "Data Science": [
        "Siddharth Verma", "Abhishek Thakur", "Nisha Gokhale", "Pranav Mehta"
    ],
    "UI/UX Design": [
        "Abhinav Chhikara", "Sneha Sen", "Rahul Kapoor"
    ],
    "Content Writing": [
        "Ananya Rao", "Kavya Malhotra", "Amit Patel"
    ]
}

SKILLS_POOL = {
    "Web Development": ["React", "JavaScript", "HTML", "CSS", "Node.js", "Express", "MongoDB", "TypeScript", "Tailwind", "Next.js", "Vue", "SQL", "Git"],
    "Mobile Apps": ["Flutter", "Dart", "Swift", "Kotlin", "Java", "React Native", "Firebase", "iOS", "Android", "API Integration", "UPI Integration"],
    "Content Writing": ["SEO", "Copywriting", "Blog Writing", "Keyword Research", "Technical Writing", "Editing", "Content Strategy", "Creative Writing", "Proofreading"],
    "UI/UX Design": ["Figma", "Adobe XD", "Wireframing", "Prototyping", "User Research", "SaaS Design", "Mobile UI", "Web UI", "Design Systems", "Illustrator"],
    "Data Science": ["Python", "R", "SQL", "Machine Learning", "Pandas", "NumPy", "Scikit-Learn", "Data Visualization", "Tableau", "TensorFlow", "Deep Learning", "NLP"]
}

JOB_TEMPLATES = {
    "Web Development": [
        ("React Developer for Indian D2C Brand E-Commerce", "We need an experienced React developer to build an e-commerce storefront for our fast-growing D2C brand in Mumbai. Must have experience with React, Tailwind CSS, and API integration. Looking for clean code and responsive mobile design. Budget: ₹{budget}."),
        ("Full Stack Node.js/React Engineer for Bengaluru Startup", "Looking for a full stack developer to help our fintech startup build a new web dashboard. Core stack is React, Node.js, Express, and MongoDB. You will implement UPI-related transaction histories and clean dashboards. Budget: ₹{budget}."),
        ("HTML/CSS/JS Developer for Local Kirana Delivery landing page", "Need a simple, fast-loading landing page built for our local online Kirana delivery startup. Must be expert in raw HTML, CSS, and vanilla JavaScript. Responsive design is a must. Budget: ₹{budget}.")
    ],
    "Mobile Apps": [
        ("Flutter App Developer for UPI & Paytm Integration", "We are building a delivery app and need a skilled Flutter developer. Must know State Management (Provider/Bloc), Firebase integration, and local Indian payment gateway APIs like Razorpay or Paytm. Budget: ₹{budget}."),
        ("Native iOS Developer (Swift) for Agri-tech Startup", "Looking for a Swift developer to update an iOS application for a Pune-based agri-tech startup. You will debug crashes, integrate map interfaces, and optimize network requests. Budget: ₹{budget}."),
        ("React Native Developer for Indian Health-tech App", "Need a React Native developer to build a cross-platform wellness tracker tailored for Indian users. App requires integration with regional language settings, charts, and push notifications. Budget: ₹{budget}.")
    ],
    "Content Writing": [
        ("SEO Blog Writer for Indian Fintech Startup", "Looking for an Indian content writer to produce 4 high-quality SEO-optimized articles per month about personal finance, taxation (GST/ITR), and mutual funds. Must write in clear English. Budget: ₹{budget}."),
        ("Technical Writer for Logistics API Documentation", "We need a technical writer to document our logistics APIs for a Delhi-NCR delivery network. You will write clear, concise documentation for integration developers. Budget: ₹{budget}."),
        ("Copywriter for D2C Cosmetics Brand landing page", "Need a compelling copywriter to rewrite our homepage copy for an organic cosmetics brand in Mumbai. Goal is to increase conversion rates. Must write catching headlines. Budget: ₹{budget}.")
    ],
    "UI/UX Design": [
        ("Figma Designer for SaaS Dashboard in Pune", "We need a UI/UX designer to design a complex SaaS dashboard in Figma for an enterprise software client in Pune. You must create high-fidelity prototypes and establish a clean design system. Budget: ₹{budget}."),
        ("Mobile App UI/UX Designer for Farmer App", "Looking for a designer to create screens for an agriculture mobile app helping farmers check crop prices. Must design simple, intuitive flows. Deliverables: Figma files with prototypes. Budget: ₹{budget}."),
        ("Website Redesign Specialist for Delhi Logistics Firm", "Our freight website looks outdated. We need a modern UI/UX redesign. You will evaluate user flows, create wireframes, and design the final layout. Budget: ₹{budget}.")
    ],
    "Data Science": [
        ("Python Machine Learning Developer for Crop Yield Prediction", "Looking for an ML expert to help build a crop yield predictive model using soil and weather data. Must be proficient in Python, Scikit-learn, and Pandas. Budget: ₹{budget}."),
        ("Data Analyst for Bangalore Retail Dashboard", "We need a data analyst in Bangalore to clean our retail sales data in SQL and build interactive Tableau dashboards for our executive team. Budget: ₹{budget}."),
        ("NLP Engineer for Hindi/English Hybrid Chatbot", "Looking for a developer to implement an NLP-based customer service chatbot that supports Hindi/English hybrid queries. Experience with HuggingFace, OpenAI API, and langchain is required. Budget: ₹{budget}.")
    ]
}

FREELANCER_BIOS = {
    "Web Development": [
        "Passionate full-stack developer based in Bengaluru with 4 years of experience building modern web apps. Worked with top Indian startups like Razorpay and Zerodha. Expert in React, Node.js, and Tailwind CSS.",
        "Experienced frontend developer based in Pune specializing in responsive websites. I build lightning-fast web pages using HTML, CSS, JavaScript, and Vue.js.",
        "Senior software engineer from Hyderabad. BTech in Computer Science. Over 8 years of experience building scalable backends in Node/SQL and pixel-perfect frontends in React."
    ],
    "Mobile Apps": [
        "Flutter developer based in Gurugram with a history of publishing iOS and Android apps. Expert in Razorpay/Paytm UPI integrations, Firebase, and maps.",
        "iOS native developer from Chennai. I write clean, optimized Swift code. Experienced in UIKit, SwiftUI, and App Store submission processes.",
        "React Native developer based in Bengaluru who loves building cross-platform apps. I focus on creating native-like user experiences and smooth animations."
    ],
    "Content Writing": [
        "Professional content writer and SEO strategist based in Delhi. I help Indian brands rank on Google by writing engaging, research-backed articles on finance and tech.",
        "Technical writer with a software development background from Noida. I write clear API documentation, developer guides, and explain complex tech simply.",
        "Conversion-focused copywriter based in Mumbai. I write landing pages, ad copies, and emails that convert visitors into paying customers for D2C brands."
    ],
    "UI/UX Design": [
        "UI/UX designer from Mumbai with 5+ years of experience. I design user-centered SaaS products and dashboards in Figma. Worked with multiple startups in Pune and Bangalore.",
        "Creative designer based in Bengaluru specializing in mobile app designs. I create gorgeous, interactive prototypes in Figma for health-tech and agri-tech apps.",
        "Web designer and wireframing expert based in Chennai. I help local startups define their visual identity and design clean, high-converting landing pages."
    ],
    "Data Science": [
        "Data scientist from Hyderabad with an MS in Analytics. Expert in Python, machine learning models, Pandas, and data wrangling. Worked on crop classification and predictive models.",
        "Data analyst and BI developer based in Bengaluru. I specialize in SQL queries, data warehousing, and building beautiful Tableau/PowerBI dashboards for retail brands.",
        "Machine learning engineer from Noida specializing in Natural Language Processing (NLP) and regional Indian language chatbot pipelines."
    ]
}

# Unify lengths of templates to prevent word_count correlation overfitting
PROPOSAL_TEMPLATES = {
    "good": [
        "Hello! I see you need a {job_name}. I am a freelance expert based in {city} with skills in {matching_skills}. I recently completed a similar project using {skills_list}. I can deliver this for ₹{job_budget} and start immediately. Here is my portfolio: github.com/dev-portfolio. Let's discuss.",
        "Hi there! I am highly interested in your project: {job_name}. As a specialist in {matching_skills} based in {city}, I can deliver top-quality results. I have worked on similar challenges for Indian startups, focusing on clean code, responsiveness, and performance using {skills_list}. Let's chat. Cheers!",
        "Greetings! Your project for a {job_name} caught my eye. I have been doing this for over 3 years in the {city} startup ecosystem and have mastered {matching_skills}. I write clean, documented code and provide free post-launch support using {skills_list}. Let's discuss details."
    ],
    "generic": [
        "Hello, I am a senior freelancer with 10 years of experience. I can do this project easily. I do all kinds of work like web development, mobile apps, writing, and design. Please hire me, I will give you cheap price and fast delivery. Thank you.",
        "Hi, I saw your job post. I am an expert. I have read the details and I can do it. Please open chat to discuss. I am highly motivated, professional, punctual, and dedicated to delivering the best possible outcome for my clients. Thanks.",
        "Dear hiring manager, I am applying for this job. I have all the skills you need. I am very hardworking and will finish on time. Please check my profile and hire me. Waiting for your reply to start working today."
    ],
    "irrelevant": [
        "Hello, I am a content writer and blogger. I can write high-quality articles for your website. I do keyword research and write SEO blogs. If you need coding or design, I can write articles for you instead. Let me know.",
        "Hi, I am a logo and graphic designer. I make awesome logos and flyers in Photoshop and Illustrator. If you need coding or data analysis, I can design a logo for your app instead. Let me know.",
        "Hey! I can build a Python machine learning model for you. I do data analysis, linear regression, and neural networks. If you need a content writer or web designer, I can build an ML model instead."
    ]
}

EXTRA_SENTENCES = [
    "I believe in transparent communication and will keep you updated daily on progress.",
    "I focus on writing clean, documented code that is easy for your team to maintain.",
    "I can start working on this immediately and dedicate 20+ hours a week.",
    "Please check my attached portfolio link for examples of similar successful launches.",
    "I am happy to hop on a Zoom or Google Meet call to discuss the milestones.",
    "I provide 30 days of free support after delivery to fix any potential bugs.",
    "I am comfortable signing an NDA before we discuss the core details."
]

def generate_skills(category, is_match=True):
    pool = SKILLS_POOL[category]
    if is_match:
        count = random.randint(min(3, len(pool)), min(7, len(pool)))
        return random.sample(pool, count)
    else:
        other_cat = random.choice([c for c in CATEGORIES if c != category])
        other_pool = SKILLS_POOL[other_cat]
        count = random.randint(2, 5)
        return random.sample(other_pool, count)

def generate_record(idx):
    scenario_roll = random.random()
    if scenario_roll < 0.35:
        scenario = "normal"
    elif scenario_roll < 0.50:
        scenario = "overpriced"
    elif scenario_roll < 0.65:
        scenario = "lazy"
    elif scenario_roll < 0.75:
        scenario = "mismatch"
    elif scenario_roll < 0.85:
        scenario = "gibberish"
    else:
        scenario = "random_noise"

    category = random.choice(CATEGORIES)
    
    # 1. Job details
    job_tpl = random.choice(JOB_TEMPLATES[category])
    is_hourly = random.random() > 0.5
    budget = random.randint(300, 4500) if is_hourly else random.randint(5000, 300000)
    
    if not is_hourly:
        budget = (budget // 1000) * 1000
    else:
        budget = (budget // 100) * 100
        if budget == 0: budget = 300
        
    job_title = job_tpl[0].replace("{budget}", f"{budget}/hr" if is_hourly else f"{budget}")
    job_desc = job_tpl[1].replace("{budget}", f"{budget}/hr" if is_hourly else f"{budget}")
    job_skills = random.sample(SKILLS_POOL[category], random.randint(3, 6))
    
    # 2. Freelancer profile settings based on scenario, seeded from real_freelancers.csv
    category_match = True
    
    if scenario == "mismatch":
        category_match = False
        freelancer_category = random.choice([c for c in CATEGORIES if c != category])
        comp_name = random.choice(REAL_FREELANCERS_BY_CAT[freelancer_category])
        row = real_freelancers_df[real_freelancers_df['name'] == comp_name].iloc[0]
        
        freelancer_name = row['name']
        freelancer_city = row['city']
        freelancer_skills = [s.strip() for s in str(row['skills']).split(',') if s.strip()]
        freelancer_bio = row['bio']
        freelancer_rating = float(row['rating'])
        freelancer_jss = float(row['jss'])
        
        base_rate = float(row['rate'])
        if not is_hourly:
            base_rate = base_rate * random.uniform(8, 20)
        freelancer_rate = int(base_rate * random.uniform(0.8, 1.2))
        
    elif scenario == "gibberish":
        category_match = False
        freelancer_name = random.choice(INDIAN_NAMES)
        freelancer_city = random.choice(CITIES)
        freelancer_skills = [random.choice(["asdf", "qwerty", "xyz"])]
        freelancer_bio = "lorem ipsum dolor sit amet, writing some random text asdfasdf."
        freelancer_rating = round(random.uniform(1.0, 3.5), 2)
        freelancer_jss = round(random.uniform(0.1, 0.60), 2)
        freelancer_rate = int(budget * random.uniform(2.0, 10.0))
        
    elif scenario == "random_noise":
        category_match = False
        freelancer_name = random.choice(INDIAN_NAMES)
        freelancer_city = random.choice(CITIES)
        
        # Pull skills randomly from all categories
        all_skills = []
        for cat_skills in SKILLS_POOL.values():
            all_skills.extend(cat_skills)
        freelancer_skills = random.sample(all_skills, random.randint(1, 10))
        
        # Build random bio from EXTRA_SENTENCES and random words
        freelancer_bio = " ".join(random.choices(EXTRA_SENTENCES, k=random.randint(1, 3)))
        freelancer_rating = round(random.uniform(1.0, 5.0), 1)
        freelancer_jss = random.randint(10, 100)
        
        # Completely random rate relative to budget
        freelancer_rate = int(budget * random.uniform(0.1, 15.0))
        
    else:
        # normal, overpriced, lazy
        freelancer_category = category
        comp_name = random.choice(REAL_FREELANCERS_BY_CAT[freelancer_category])
        row = real_freelancers_df[real_freelancers_df['name'] == comp_name].iloc[0]
        
        freelancer_name = row['name']
        freelancer_city = row['city']
        freelancer_skills = [s.strip() for s in str(row['skills']).split(',') if s.strip()]
        freelancer_bio = row['bio']
        freelancer_rating = float(row['rating'])
        freelancer_jss = float(row['jss'])
        
        base_rate = float(row['rate'])
        if not is_hourly:
            base_rate = base_rate * random.uniform(8, 20)
            
        if scenario == "overpriced":
            freelancer_rate = int(base_rate * random.uniform(2.5, 6.0))
        else:
            freelancer_rate = int(base_rate * random.uniform(0.8, 1.2))
            
    # Round rate
    if is_hourly:
        freelancer_rate = max(50, (freelancer_rate // 50) * 50)
    else:
        freelancer_rate = max(500, (freelancer_rate // 500) * 500)

    # 3. Proposal Cover Letter based on scenario
    proposal_quality = "generic"
    if scenario == "lazy":
        proposal_text = random.choice([
            "Hi, I can do this project. Open chat to discuss. Thanks.",
            "Hire me. I am under budget and can start right now.",
            "I have matches skills. Open inbox.",
            "Yes, I can build this. Please contact me immediately."
        ])
    elif scenario == "mismatch":
        tpl = random.choice(PROPOSAL_TEMPLATES["irrelevant"])
        proposal_text = tpl
        num_extra = random.randint(0, 8)
        if num_extra > 0:
            extra = random.sample(EXTRA_SENTENCES, min(num_extra, len(EXTRA_SENTENCES)))
            proposal_text = proposal_text + " " + " ".join(extra)
    elif scenario == "gibberish":
        proposal_text = "asdfasdf qwerty qwerty asdfasdf bla bla bla."
    elif scenario == "random_noise":
        # Random combination of sentences/words
        words = ["React", "Python", "Flutter", "Figma", "writer", "build", "develop", "optimize", "deliver", "UPI", "project", "code", "design"]
        proposal_text = "Hi, I am " + freelancer_name + ". I can help you with " + " ".join(random.choices(words, k=5)) + ". " + " ".join(random.choices(EXTRA_SENTENCES, k=random.randint(0, 3)))
    else:
        proposal_quality = random.choice(["good", "generic"])
        tpl = random.choice(PROPOSAL_TEMPLATES[proposal_quality])
        matching_skills = ", ".join(list(set(job_skills) & set(freelancer_skills))[:3])
        if not matching_skills:
            matching_skills = "your requirements"
        skills_list = ", ".join(job_skills[:3])
        
        proposal_text = tpl.format(
            job_name=job_title,
            matching_skills=matching_skills,
            skills_list=skills_list,
            job_budget=budget,
            city=freelancer_city
        )
        
        # Data Augmentation: randomly append extra sentences to vary lengths between 40 and 160+ words
        num_extra = random.randint(0, 8)
        if num_extra > 0:
            extra = random.sample(EXTRA_SENTENCES, min(num_extra, len(EXTRA_SENTENCES)))
            proposal_text = proposal_text + " " + " ".join(extra)

    # 4. Strict Label Probability Assignments for Scenario Splits
    if scenario == "overpriced":
        overlap = len(set(job_skills) & set(freelancer_skills))
        overlap_ratio = overlap / len(job_skills) if len(job_skills) > 0 else 0
        if overlap_ratio >= 0.75 and freelancer_rating >= 4.7:
            p = 0.22  # Target 22% base probability to calibrate model predictions
        else:
            p = 0.02
        is_hired = 1 if random.random() < p else 0
        
    elif scenario == "lazy":
        overlap = len(set(job_skills) & set(freelancer_skills))
        overlap_ratio = overlap / len(job_skills) if len(job_skills) > 0 else 0
        if overlap_ratio >= 0.75 and freelancer_jss >= 0.90:
            p = 0.30  # Target exact 30% probability
        else:
            p = 0.02
        is_hired = 1 if random.random() < p else 0
        
    elif scenario in ["mismatch", "gibberish"]:
        is_hired = 0
        
    elif scenario == "random_noise":
        # Low probability by default for random noise
        overlap = len(set(job_skills) & set(freelancer_skills))
        overlap_ratio = overlap / len(job_skills) if len(job_skills) > 0 else 0
        rate_ratio = freelancer_rate / budget if budget > 0 else 1.0
        p = 0.01
        if overlap_ratio >= 0.5 and rate_ratio <= 1.2 and freelancer_rating >= 4.0:
            p = 0.25
        is_hired = 1 if random.random() < p else 0
        
    else:
        # Normal scenario
        p = 0.05
        
        # Skill overlap (up to 0.40)
        overlap = len(set(job_skills) & set(freelancer_skills))
        max_overlap = len(job_skills)
        overlap_ratio = overlap / max_overlap if max_overlap > 0 else 0
        p += overlap_ratio * 0.40
        
        # Rate ratio contribution
        rate_ratio = freelancer_rate / budget
        if rate_ratio <= 0.9:
            p += 0.25
        elif rate_ratio <= 1.1:
            p += 0.15
        elif rate_ratio <= 1.3:
            p += 0.02
            
        # Proposal template type contribution
        if proposal_quality == "good":
            p += 0.15
        else:
            p += 0.02
            
        # Reputation contribution
        if freelancer_rating >= 4.8 and freelancer_jss >= 0.95:
            p += 0.10
        elif freelancer_rating < 4.2 or freelancer_jss < 0.80:
            p -= 0.20
            
        p = max(0.01, min(0.95, p))
        is_hired = 1 if random.random() < p else 0
        
    return {
        "id": idx,
        "job_title": job_title,
        "job_description": job_desc,
        "job_skills": ", ".join(job_skills),
        "job_budget": budget,
        "is_hourly": 1 if is_hourly else 0,
        "freelancer_name": freelancer_name,
        "freelancer_city": freelancer_city,
        "freelancer_skills": ", ".join(freelancer_skills),
        "freelancer_bio": freelancer_bio,
        "freelancer_rate": freelancer_rate,
        "freelancer_rating": freelancer_rating,
        "freelancer_jss": freelancer_jss,
        "proposal_text": proposal_text,
        "is_hired": is_hired
    }

# Generate 8000 records
random.seed(42)
records = [generate_record(i) for i in range(8000)]

# Write to CSV
with open("data/freelance_dataset.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

print(f"Generated {len(records)} localized records inside data/freelance_dataset.csv")

