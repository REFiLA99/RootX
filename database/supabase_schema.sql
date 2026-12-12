CREATE TABLE IF NOT EXISTS public.farmer_profiles (
    user_id uuid PRIMARY KEY REFERENCES auth.users (id) ON DELETE CASCADE,
    full_name text NOT NULL CHECK (char_length(full_name) BETWEEN 1 AND 120),
    username text NOT NULL CHECK (username ~ '^[a-z0-9_.-]{3,32}$'),
    email text NOT NULL,
    mobile_number text NOT NULL CHECK (mobile_number ~ '^\+[1-9][0-9]{7,14}$'),
    state text CHECK (state IS NULL OR char_length(state) <= 100),
    district text CHECK (district IS NULL OR char_length(district) <= 100),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX IF NOT EXISTS farmer_profiles_username_unique
    ON public.farmer_profiles (lower(username));

CREATE UNIQUE INDEX IF NOT EXISTS farmer_profiles_email_unique
    ON public.farmer_profiles (lower(email));

ALTER TABLE public.farmer_profiles ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON TABLE public.farmer_profiles FROM anon, authenticated;
GRANT SELECT ON TABLE public.farmer_profiles TO authenticated;

DROP POLICY IF EXISTS "Farmers can read their own profile" ON public.farmer_profiles;
CREATE POLICY "Farmers can read their own profile"
    ON public.farmer_profiles
    FOR SELECT
    TO authenticated
    USING ((SELECT auth.uid()) = user_id);

CREATE OR REPLACE FUNCTION public.create_farmer_profile()
RETURNS trigger
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = ''
AS $$
BEGIN
    INSERT INTO public.farmer_profiles (
        user_id,
        full_name,
        username,
        email,
        mobile_number,
        state,
        district
    )
    VALUES (
        NEW.id,
        btrim(COALESCE(NEW.raw_user_meta_data ->> 'full_name', '')),
        lower(btrim(COALESCE(NEW.raw_user_meta_data ->> 'username', ''))),
        lower(btrim(COALESCE(NEW.email, ''))),
        btrim(COALESCE(NEW.raw_user_meta_data ->> 'mobile_number', '')),
        nullif(btrim(COALESCE(NEW.raw_user_meta_data ->> 'state', '')), ''),
        nullif(btrim(COALESCE(NEW.raw_user_meta_data ->> 'district', '')), '')
    );
    RETURN NEW;
END;
$$;

REVOKE ALL ON FUNCTION public.create_farmer_profile() FROM PUBLIC, anon, authenticated;

DROP TRIGGER IF EXISTS on_auth_user_created_farmer_profile ON auth.users;
CREATE TRIGGER on_auth_user_created_farmer_profile
    AFTER INSERT ON auth.users
    FOR EACH ROW
    EXECUTE FUNCTION public.create_farmer_profile();
