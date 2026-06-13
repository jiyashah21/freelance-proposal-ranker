import os
import random
import csv
import pandas as pd

# Define lists of components to generate realistic job descriptions

legit_titles = [
    "Frontend React Developer", "Python Backend Engineer", "UI/UX Designer", "Content Writer & SEO Specialist",
    "Digital Marketing Executive", "Full Stack Developer (MERN)", "Data Analyst", "Flutter Developer",
    "Social Media Manager", "Technical Writer", "Graphic Designer", "QA Automation Engineer",
    "Product Manager", "DevOps Engineer", "Sales Development Representative", "HR Specialist"
]

legit_companies = [
    "Tech Mahindra", "Infosys", "Wipro", "TCS", "HDFC Bank", "Razorpay", "Swiggy", "Zomato",
    "Flipkart", "Ola Cabs", "InMobi", "Freshworks", "Zoho Corporation", "Cognizant", "Accenture"
]

legit_skills = [
    "React, JavaScript, HTML, CSS", "Python, Django, PostgreSQL, REST APIs", "Figma, Adobe XD, Wireframing",
    "SEO, Blog Writing, Keyword Research", "Google Ads, Facebook Ads, Analytics", "React, Node.js, Express, MongoDB",
    "Python, SQL, Tableau, Pandas", "Flutter, Dart, Firebase, iOS, Android", "Canva, Photoshop, Social Media strategy",
    "Technical Writing, Markdown, API Documentation", "Photoshop, Illustrator, Vector Graphics", "Selenium, Python, PyTest",
    "Agile, Scrum, Product Roadmaps", "AWS, Docker, Kubernetes, CI/CD", "Lead Generation, Cold Calling, CRM",
    "Recruitment, Employee Engagement, HR Policies"
]

legit_bodies = [
    "We are looking for a skilled {title} to join our growing team. You will be responsible for developing high-quality software, collaborating with cross-functional teams, and implementing clean code practices. Requirements include 2+ years of experience, strong communication skills, and expertise in {skills}.",
    "Join {company} as a {title}! In this role, you will lead the design and development of our core products. We value innovation, continuous learning, and clean engineering. The ideal candidate has experience with {skills} and is passionate about solving complex user problems.",
    "Our team is seeking a remote {title} for a contract of 6 months. You will work closely with our product managers and engineers to deliver critical updates. Strong proficiency in {skills} is required. We offer a competitive budget and flexible working hours.",
    "We are hiring a contract-based {title}. Responsibilities include drafting technical documentation, optimizing workflows, and deploying updates using {skills}. Candidate must be self-motivated and comfortable working in a fast-paced startup environment."
]

scam_titles = [
    "Work from Home Data Entry Clerk", "Typing Job - PDF to Word Converter", "Online Typing Assistant",
    "Part-time Captcha Entry Operator", "Remote Administrative Assistant", "Virtual Formatting Assistant",
    "Easy Data Entry Work", "Copy-Paste Specialist", "Online Form Filler", "Simple Writing Assistant"
]

scam_contacts = [
    "Contact our HR director directly on Telegram @{handle} to start your interview process.",
    "To apply, please message our hiring manager on Telegram at @{handle} immediately.",
    "For instant registration, text us on Telegram @{handle}.",
    "Interested candidates must contact @{handle} on Telegram to get started.",
    "Please send a message via WhatsApp at +91 {whatsapp} to complete your application.",
    "Contact our recruitment office on WhatsApp +91 {whatsapp} for job details."
]

scam_triggers = [
    "A refundable security deposit of ₹{deposit} is required for software training materials.",
    "An initial registration fee of ₹{deposit} must be paid before account activation. This will be returned with your first paycheck.",
    "We will send you a Western Union check to purchase your home office setup equipment. You will need to cash it and send back the balance.",
    "You must pay ₹{deposit} for the mandatory training guide and certificate of completion.",
    "Security insurance fee of ₹{deposit} is mandatory before we assign typing files to you.",
    "We provide all equipment, but a security clearance fee of ₹{deposit} is needed for dispatch."
]

scam_high_payouts = [
    "Earn up to ₹3,000 to ₹5,000 daily for just 2 hours of simple copy-paste work.",
    "Guaranteed weekly salary of ₹35,000. No experience required. Students and homemakers welcome!",
    "Earn 50,000 INR per week doing PDF typing. Simple text translation from home.",
    "No qualifications needed. High payout of ₹40,000 per month for online form filling."
]

scam_bodies = [
    "Urgent hiring for {title}! We need remote workers to convert PDF files into Microsoft Word documents. {payout} No previous training needed. {trigger} {contact}",
    "We are seeking an {title} to perform simple typing and copy-paste work from home. Flexible hours, work whenever you want. {payout} {contact} Note: {trigger}",
    "Earn easy money now! Job opening for {title}. Just type captcha images or fill out online survey forms. {payout} {trigger} Message @{handle} on Telegram now.",
    "Looking for candidates for {title}. The job is very simple and takes 2-3 hours a day. {payout} {contact} To proceed, a small training fee of ₹{deposit} is required."
]

def generate_legit_job():
    title = random.choice(legit_titles)
    company = random.choice(legit_companies)
    idx = legit_titles.index(title)
    skills = legit_skills[idx]
    body_tmpl = random.choice(legit_bodies)
    description = body_tmpl.format(title=title, company=company, skills=skills)
    
    # Add a normal salary/budget mention or generic corporate footer
    salary_mention = f" Budget/Salary: ₹{random.randint(25, 90) * 1000} - ₹{random.randint(100, 250) * 1000} per annum."
    if random.random() > 0.5:
        description += salary_mention
        
    return description, 0

def generate_scam_job():
    title = random.choice(scam_titles)
    handle = random.choice(["hr_teams_india", "recruit_career_desk", "workfromhome_hr", "jobs_manager_in", "instant_job_desk", "tele_recruit", "career_board_india"])
    whatsapp = f"{random.randint(70000, 99999)}{random.randint(10000, 99999)}"
    deposit = random.choice([499, 999, 1200, 1500, 2000, 2500])
    contact = random.choice(scam_contacts).format(handle=handle, whatsapp=whatsapp)
    trigger = random.choice(scam_triggers).format(deposit=deposit)
    payout = random.choice(scam_high_payouts)
    
    body_tmpl = random.choice(scam_bodies)
    description = body_tmpl.format(title=title, payout=payout, trigger=trigger, contact=contact, handle=handle, whatsapp=whatsapp, deposit=deposit)
    
    # Randomly add email address (often free emails)
    if random.random() > 0.5:
        free_email = random.choice(["recruitmentoffice99@gmail.com", "career.typing.india@gmail.com", "work.from.home.hr9@yahoo.com", "typingjobs.corp@outlook.com"])
        description += f" Send email to {free_email}."
        
    return description, 1

def main():
    print("Generating job fraud dataset...")
    data = []
    
    # Generate 1000 legitimate jobs
    for _ in range(1000):
        desc, label = generate_legit_job()
        data.append({"job_description": desc, "is_fraud": label})
        
    # Generate 1000 scam jobs
    for _ in range(1000):
        desc, label = generate_scam_job()
        data.append({"job_description": desc, "is_fraud": label})
        
    # Shuffle the dataset
    random.shuffle(data)
    
    # Write to CSV
    os.makedirs("data", exist_ok=True)
    df = pd.DataFrame(data)
    dataset_path = "data/fraud_dataset.csv"
    df.to_csv(dataset_path, index=False)
    print(f"Successfully generated {len(df)} samples and saved to {dataset_path}")
    print(df['is_fraud'].value_counts())

if __name__ == "__main__":
    main()
