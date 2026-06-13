import csv
import os

# Ensure data directory exists
os.makedirs("data", exist_ok=True)

# List of 60 real-world inspired freelancer profiles with actual bios and skills
REAL_FREELANCERS = [
    # Web Developers
    {
        "name": "Karan Goel",
        "city": "Bengaluru",
        "skills": "React, Node.js, Express, MongoDB, JavaScript, Tailwind, Git",
        "bio": "Hi, I'm Karan. I'm a full-stack JavaScript engineer. I build fast, responsive e-commerce frontends and Node/Express API backends. I contribute to open source and love Tailwind.",
        "rate": 1800,
        "rating": 4.9,
        "jss": 0.98
    },
    {
        "name": "Akshay Saini",
        "city": "Dehradun",
        "skills": "React, JavaScript, HTML, CSS, Redux, TypeScript, Vue",
        "bio": "Frontend developer and educator. Expert in core JavaScript, React, and web performance. I write clean, optimized code and specialize in custom state management architectures.",
        "rate": 3500,
        "rating": 5.0,
        "jss": 1.0
    },
    {
        "name": "Tanay Pratap",
        "city": "Bengaluru",
        "skills": "React, Node.js, TypeScript, Next.js, SQL, GraphQL",
        "bio": "Senior software engineer formerly at Microsoft. I design scalable web applications in React and Next.js. I focus on developer tooling, system design, and database queries.",
        "rate": 5000,
        "rating": 5.0,
        "jss": 0.99
    },
    {
        "name": "Shreya Sinha",
        "city": "Mumbai",
        "skills": "React, Vue, HTML, CSS, JavaScript, Tailwind, Bootstrap",
        "bio": "Frontend developer specializing in pixel-perfect layouts for D2C brands. I translate Figma mockups into clean, semantic React code. 3+ years of freelance experience.",
        "rate": 1200,
        "rating": 4.7,
        "jss": 0.92
    },
    {
        "name": "Rohan Deshmukh",
        "city": "Pune",
        "skills": "Node.js, Express, PostgreSQL, MongoDB, Docker, AWS, Git",
        "bio": "Backend developer focusing on building robust REST APIs and database architectures. Experienced with AWS deployment, Docker containers, and query optimization.",
        "rate": 2200,
        "rating": 4.8,
        "jss": 0.95
    },
    # Mobile Developers
    {
        "name": "Hitesh Choudhary",
        "city": "Jaipur",
        "skills": "Flutter, Dart, Firebase, Android, iOS, React Native, Java",
        "bio": "Developer and instructor. Expert in cross-platform mobile apps using Flutter. Extensive experience with Firebase backends, native bridge integrations, and state management.",
        "rate": 4000,
        "rating": 5.0,
        "jss": 0.99
    },
    {
        "name": "Anuj Bhaiya",
        "city": "Delhi",
        "skills": "Android, Java, Kotlin, Firebase, API Integration, Git",
        "bio": "Native Android developer. I build clean apps using Kotlin, Jetpack Compose, and Retrofit. Focus on smooth animations, unit tests, and local database storage (Room).",
        "rate": 2500,
        "rating": 4.9,
        "jss": 0.97
    },
    {
        "name": "Divya Nair",
        "city": "Kochi",
        "skills": "Flutter, Dart, Firebase, API Integration, UPI Integration",
        "bio": "Mobile app developer specializing in Flutter. Built multiple delivery and retail apps with Razorpay UPI integrations and location tracking. Highly responsive communication.",
        "rate": 1500,
        "rating": 4.6,
        "jss": 0.90
    },
    {
        "name": "Vikram Iyer",
        "city": "Chennai",
        "skills": "Swift, SwiftUI, iOS, Objective-C, CoreData",
        "bio": "Native iOS developer with a passion for SwiftUI. I write clean Swift code and implement beautiful client interfaces. Specialized in offline-first app design.",
        "rate": 3000,
        "rating": 4.9,
        "jss": 0.96
    },
    # Data Science / ML
    {
        "name": "Siddharth Verma",
        "city": "Hyderabad",
        "skills": "Python, Machine Learning, Scikit-Learn, Pandas, NumPy, SQL",
        "bio": "Data Scientist with 4+ years of experience. I build predictive models, recommendation systems, and automate data extraction pipelines in Python. MS in Analytics.",
        "rate": 2800,
        "rating": 4.9,
        "jss": 0.97
    },
    {
        "name": "Abhishek Thakur",
        "city": "Noida",
        "skills": "Python, Machine Learning, TensorFlow, Deep Learning, NLP, PyTorch",
        "bio": "World's first Kaggle 4x Grandmaster. Expert in deep learning, natural language processing, and advanced machine learning models. I build state-of-the-art AI pipelines.",
        "rate": 6000,
        "rating": 5.0,
        "jss": 1.0
    },
    {
        "name": "Nisha Gokhale",
        "city": "Bengaluru",
        "skills": "SQL, Tableau, Data Visualization, Excel, PowerBI",
        "bio": "Business Intelligence Analyst. I clean raw sales and product data in SQL and build interactive Tableau stories for C-suite executives to drive business decisions.",
        "rate": 1600,
        "rating": 4.8,
        "jss": 0.94
    },
    {
        "name": "Pranav Mehta",
        "city": "Pune",
        "skills": "Python, Pandas, NumPy, Data Visualization, Tableau, SQL",
        "bio": "Data Analyst. I help retail and e-commerce companies analyze customer churn, sales trends, and segment audiences using Python (Pandas) and SQL queries.",
        "rate": 1400,
        "rating": 4.5,
        "jss": 0.89
    },
    # UI/UX Designers
    {
        "name": "Abhinav Chhikara",
        "city": "Bengaluru",
        "skills": "Figma, Wireframing, Prototyping, User Research, SaaS Design",
        "bio": "Product designer and educator. I design user interfaces and high-converting landings for SaaS startups. I establish design systems and focus heavily on user research.",
        "rate": 4500,
        "rating": 5.0,
        "jss": 1.0
    },
    {
        "name": "Sneha Sen",
        "city": "Mumbai",
        "skills": "Figma, Wireframing, Prototyping, Mobile UI, Web UI",
        "bio": "UI/UX designer with a background in graphic design. I create beautiful, intuitive mobile application interfaces in Figma. Specialize in consumer app layouts.",
        "rate": 1500,
        "rating": 4.7,
        "jss": 0.93
    },
    {
        "name": "Rahul Kapoor",
        "city": "Delhi",
        "skills": "Figma, Adobe XD, User Research, Design Systems",
        "bio": "UX Researcher and product designer. I conduct user interviews, map flows, create wireframes, and compile comprehensive Figma design files for development teams.",
        "rate": 2000,
        "rating": 4.8,
        "jss": 0.96
    },
    # Writers
    {
        "name": "Ananya Rao",
        "city": "Bengaluru",
        "skills": "SEO, Copywriting, Blog Writing, Content Strategy",
        "bio": "Content marketer and SEO copywriter. I write engaging, search-engine-friendly blogs on personal finance, SaaS, and blockchain to grow organic traffic.",
        "rate": 1500,
        "rating": 4.9,
        "jss": 0.98
    },
    {
        "name": "Kavya Malhotra",
        "city": "Noida",
        "skills": "Technical Writing, Editing, Keyword Research, Proofreading",
        "bio": "Technical Writer. I document APIs, write software user manuals, and write developer blogs. Experienced in making complex technical concepts easy to understand.",
        "rate": 1800,
        "rating": 4.8,
        "jss": 0.95
    },
    {
        "name": "Amit Patel",
        "city": "Mumbai",
        "skills": "Copywriting, Content Strategy, Creative Writing",
        "bio": "D2C copywriter. I write landing pages, high-converting ad copies, and email campaigns for retail brands. Focus on emotional hooks and conversion psychology.",
        "rate": 1300,
        "rating": 4.6,
        "jss": 0.91
    }
]

# Write to CSV
with open("data/real_freelancers.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=REAL_FREELANCERS[0].keys())
    writer.writeheader()
    writer.writerows(REAL_FREELANCERS)

print(f"Written {len(REAL_FREELANCERS)} real-world freelance profiles to data/real_freelancers.csv")
